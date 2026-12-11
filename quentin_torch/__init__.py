"""Entraînement OVSMC du notebook de Quentin."""

import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F


def image_torch(images, appareil):
    """Convertir les images NumPy NHWC vers la forme NCHW des convolutions."""
    return torch.as_tensor(images, dtype=torch.float32, device=appareil).permute(0, 3, 1, 2).contiguous(
        memory_format=torch.channels_last
    )


def log_densite_normale(x, mu, sigma):
    return (-0.5 * (math.log(2 * math.pi) + 2 * sigma.log() + ((x - mu) / sigma).square())).sum(dim=-1)


def score_pixels(y, logits):
    """Même écrêtage à 10⁻⁶ que sous Keras, évalué dans l’espace des logits."""
    borne = math.log(999_999)
    logits = logits.clamp(-borne, borne)
    return (y * logits - F.softplus(logits)).sum(dim=(1, 2, 3))


def rejouer_memoire(gru, transformation_latente, h, x, encodages):
    x_transforme = transformation_latente(x)
    entrees = torch.cat((x_transforme, encodages.expand(len(x), -1, -1)), dim=-1)
    return gru(entrees, h.unsqueeze(0).contiguous())[0]


def parametres_transition(reseaux, h):
    a = reseaux["transition_commune"](h)
    return reseaux["transition_mu"](a), reseaux["transition_sigma"](a)


def proposer(reseaux, h, encodage):
    entree = torch.cat((h, encodage.expand(len(h), -1)), dim=-1)
    a = reseaux["proposition2"](reseaux["proposition1"](entree))
    return reseaux["proposition_mu"](a), reseaux["proposition_sigma"](a)


def poids_proposes(reseaux, image, encodage, h, bruit, score_observation=None):
    mu_q, sigma_q = proposer(reseaux, h, encodage)
    x = mu_q + sigma_q * bruit
    mu_p, sigma_p = parametres_transition(reseaux, h)
    entree = torch.cat((reseaux["transformation_latente"](x), h), dim=-1)
    logits = reseaux["decodeur"](entree)
    score = score_pixels if score_observation is None else score_observation
    log_poids = (score(image, logits) + log_densite_normale(x, mu_p, sigma_p)
                 - log_densite_normale(x, mu_q, sigma_q))
    return x, log_poids, logits


def ancetres(log_poids, nombre, alea):
    poids_cumules = log_poids.softmax(dim=0).cumsum(0)
    uniformes = torch.rand(nombre, device=log_poids.device, generator=alea)
    return torch.searchsorted(poids_cumules, uniformes).clamp_max(len(log_poids) - 1)


def copier_reseaux(reseaux):
    return {nom: {cle: valeur.detach().cpu().clone() for cle, valeur in reseau.state_dict().items()}
            for nom, reseau in reseaux.items()}


def restaurer_reseaux(reseaux, poids):
    for nom, reseau in reseaux.items():
        reseau.load_state_dict(poids[nom])


def sauvegarder(resultat, chemin):
    chemin = Path(chemin)
    chemin.parent.mkdir(exist_ok=True, parents=True)
    temporaire = chemin.with_suffix(chemin.suffix + ".tmp")
    torch.save(resultat, temporaire)
    temporaire.replace(chemin)


def entrainer(reseaux, images, *, nombre_images=None, N=20, L=5, longueur_fenetre=40,
              graine=42, reprise=None, suivre=None, intervalle=250, graphe_cuda=True,
              checkpoint=None, intervalle_checkpoint=1000, apres_checkpoint=None,
              rendre_video=None, score_observation=None, erreur_observation=None, rendre_predictions=None,
              rendre_image=None, taux_adam=1e-4, taux_premiere_convolution=None):
    """Parcourir les images dans l’ordre, avec deux mises à jour Adam par image."""
    if min(intervalle, intervalle_checkpoint, N, L, longueur_fenetre) < 1:
        raise ValueError("Les tailles du filtre et l'intervalle de suivi doivent être positifs.")
    fin = len(images) if nombre_images is None else nombre_images
    if not 2 <= fin <= len(images):
        raise ValueError("Le nombre d'images doit être compris entre 2 et la taille de la vidéo.")
    appareil = next(reseaux["encodeur"].parameters()).device
    rendre_video = image_torch if rendre_video is None else rendre_video
    video = rendre_video(images[:fin], appareil)
    empreinte = hashlib.sha256(np.ascontiguousarray(images).view(np.uint8)).hexdigest()
    alea = torch.Generator(device=appareil).manual_seed(graine)
    encodeur = reseaux["encodeur"].eval()
    reseaux["decodeur"].eval()
    gru = reseaux["gru"].train()
    transform = reseaux["transformation_latente"]
    taille_h = gru.hidden_size
    taille_x = reseaux["transition_mu"].out_features
    noms_proposition = ("encodeur", "proposition1", "proposition2", "proposition_mu", "proposition_sigma", "gru")
    noms_modele = ("transition_commune", "transition_mu", "transition_sigma", "transformation_latente", "decodeur")
    params_q, params_p = (
        tuple(p for nom in groupe for p in reseaux[nom].parameters())
        for groupe in (noms_proposition, noms_modele)
    )
    cuda = appareil.type == "cuda"
    groupes_q = params_q
    if taux_premiere_convolution is not None:
        premier = encodeur.bloc[1].weight
        groupes_q = [dict(params=[p for p in params_q if p is not premier]),
                     dict(params=[premier], lr=taux_premiere_convolution)]
    options_adam = dict(lr=taux_adam, eps=1e-7, fused=cuda, capturable=cuda)
    optim_q = torch.optim.Adam(groupes_q, **options_adam)
    optim_p = torch.optim.Adam(params_p, **options_adam)
    reglages = (N, L, longueur_fenetre, empreinte, appareil.type)
    mesures = torch.empty((fin - 1, 4), device=appareil)
    if reprise is None:
        debut = 1
        with torch.no_grad():
            h = torch.randn((N, taille_h), generator=alea, device=appareil)
            bruit = torch.randn((N, taille_x), generator=alea, device=appareil)
            premiere = video[:1]
            image = premiere if rendre_image is None else rendre_image(premiere)
            x, log_poids, _ = poids_proposes(reseaux, image, encodeur(premiere), h, bruit, score_observation)
        etat = (h, x[:, None, :], log_poids)
    else:
        if tuple(reprise["reglages"]) != reglages:
            raise ValueError("La reprise doit utiliser la même vidéo, les mêmes particules et le même backend.")
        debut = reprise["prochain_instant"]
        if not 1 <= debut < fin:
            raise ValueError("La reprise doit ajouter des images à la fenêtre déjà traitée.")
        restaurer_reseaux(reseaux, reprise["reseaux"])
        optim_q.load_state_dict(reprise["optimiseur_proposition"])
        optim_p.load_state_dict(reprise["optimiseur_modele"])
        alea.set_state(reprise["alea"])
        etat = tuple(valeur.to(appareil) for valeur in reprise["etat"])
        mesures[:debut - 1].copy_(reprise["mesures"])

    def memoire(h, x, indices, encodages):
        return rejouer_memoire(gru, transform, h[indices], x[indices], encodages)

    def mettre_a_jour(perte, groupe, optimiseur):
        gradients = torch.autograd.grad(perte, groupe)
        for parametre, gradient in zip(groupe, gradients, strict=True):
            # cuDNN peut renvoyer un gradient NCHW pour un poids channels-last.
            if cuda and gradient.stride() != parametre.stride():
                gradient = gradient.new_empty_strided(parametre.shape, parametre.stride()).copy_(gradient)
            parametre.grad = gradient
        optimiseur.step()
        optimiseur.zero_grad(set_to_none=True)

    def une_image(etat, fenetre, pleine):
        h, x, log_poids = etat
        image = fenetre[-1:] if rendre_image is None else rendre_image(fenetre[-1:])

        # 1. SÉLECTIONNER L ANCÊTRES POUR LA PROPOSITION
        selection_q = ancetres(log_poids, L, alea)
        encodages = encodeur(fenetre)
        sequence_q = memoire(h, x, selection_q, encodages[:-1])
        bruit_q = torch.randn((L, taille_x), generator=alea, device=appareil)
        _, scores_q, _ = poids_proposes(reseaux, image, encodages[-1:], sequence_q[:, -1], bruit_q, score_observation)
        perte_q = math.log(L) - scores_q.logsumexp(0)

        # 2. METTRE À JOUR LA PROPOSITION
        mettre_a_jour(perte_q, params_q, optim_q)

        # 3. SÉLECTIONNER N ANCÊTRES DANS LA POPULATION PRÉCÉDENTE
        selection_p = ancetres(log_poids, N, alea)
        # La proposition utilise maintenant ses paramètres mis à jour à l'étape 2
        with torch.no_grad():
            encodages = encodeur(fenetre)

        # 4. CALCULER LA PERTE ET LES GRADIENTS DU MODÈLE
        sequence_p = memoire(h, x, selection_p, encodages[:-1])
        bruit_p = torch.randn((N, taille_x), generator=alea, device=appareil)
        x_nouveaux, scores_p, logits = poids_proposes(reseaux, image, encodages[-1:], sequence_p[:, -1], bruit_p,
                                                     score_observation)
        perte_p = math.log(N) - scores_p.logsumexp(0)

        # 5. PRÉPARER LE DÉPLACEMENT DE LA FENÊTRE
        bord_suivant = sequence_p[:, 0].detach() if pleine else h[selection_p]

        # 6. METTRE À JOUR LE MODÈLE
        mettre_a_jour(perte_p, params_p, optim_p)

        # 7. CONSERVER LE NOUVEL ÉTAT DU FILTRE
        with torch.no_grad():
            x_suivant = torch.cat((x[selection_p], x_nouveaux[:, None]), dim=1)[:, -longueur_fenetre:]
            poids = scores_p.softmax(0)
            ess = poids.square().sum().reciprocal()
            if erreur_observation is None:
                predictions = logits.sigmoid()
                moyenne = (poids[:, None, None, None] * predictions).sum(0)
                visible = image[0] != 0.5
                erreur = ((moyenne - image[0]).square() * visible).sum() / visible.sum()
            else:
                erreur = erreur_observation(image, logits, poids)
                predictions = logits.detach()
            suivi = torch.stack((perte_q, perte_p, ess, erreur))
        return (bord_suivant, x_suivant, scores_p.detach()), suivi, predictions

    chrono = perf_counter()
    duree_precedente = reprise.get("duree_cumulee_s", reprise["duree_s"]) if reprise else 0.0

    def etat_sauvegarde(instant, valeurs, predictions):
        duree = perf_counter() - chrono
        if rendre_predictions is not None:
            predictions = rendre_predictions(predictions)
        return dict(reglages=reglages, prochain_instant=instant, reseaux=copier_reseaux(reseaux),
                    etat=tuple(valeur.detach().cpu() for valeur in etat),
                    optimiseur_proposition=optim_q.state_dict(), optimiseur_modele=optim_p.state_dict(),
                    alea=alea.get_state(), mesures=valeurs.clone(), predictions=predictions.detach().cpu(),
                    duree_s=duree, duree_cumulee_s=duree_precedente + duree)

    def enregistrer(resultat):
        sauvegarder(resultat, checkpoint)
        if apres_checkpoint is not None:
            apres_checkpoint(resultat)

    graphe = None
    # Trois pas à taille fixe initialisent cuDNN sur le flux de capture.
    premier_pas_fixe = max(debut, longueur_fenetre)
    pas_capture = premier_pas_fixe + 3
    capturer = cuda and graphe_cuda and pas_capture < fin
    if capturer:
        flux_capture = torch.cuda.Stream(device=appareil)
        flux_principal = torch.cuda.current_stream(appareil)
    for t in range(debut, fin):
        pleine = t >= longueur_fenetre
        fenetre = video[max(0, t - longueur_fenetre):t + 1]
        if capturer and t == pas_capture:
            etat_fixe = tuple(valeur.contiguous().clone() for valeur in etat)
            format_fenetre = torch.channels_last if fenetre.ndim == 4 else torch.preserve_format
            fenetre_fixe = fenetre.clone(memory_format=format_fenetre)
            graphe = torch.cuda.CUDAGraph()
            graphe.register_generator_state(alea)
            with torch.cuda.graph(graphe, stream=flux_capture):
                suivant, suivi_fixe, predictions_fixes = une_image(etat_fixe, fenetre_fixe, True)
                for destination, valeur in zip(etat_fixe, suivant, strict=True):
                    destination.copy_(valeur)
        if capturer and premier_pas_fixe <= t < pas_capture:
            flux_capture.wait_stream(flux_principal)
            with torch.cuda.stream(flux_capture):
                etat, suivi, predictions = une_image(etat, fenetre, pleine)
            flux_principal.wait_stream(flux_capture)
        elif graphe is None:
            etat, suivi, predictions = une_image(etat, fenetre, pleine)
        else:
            fenetre_fixe.copy_(fenetre)
            graphe.replay()
            etat, suivi, predictions = etat_fixe, suivi_fixe, predictions_fixes
        mesures[t - 1].copy_(suivi)

        # Transférer les métriques par blocs pour éviter une synchronisation à chaque image.
        instant = t + 1
        publier = instant % intervalle == 0 or instant == fin
        sauvegarde_periodique = checkpoint is not None and instant % intervalle_checkpoint == 0 and instant < fin
        if publier or sauvegarde_periodique:
            valeurs = mesures[:t].cpu()
            if not torch.isfinite(valeurs).all():
                raise RuntimeError(f"Perte ou poids non finis avant l'image {instant}.")
            if sauvegarde_periodique:
                enregistrer(etat_sauvegarde(instant, valeurs, predictions))
            if publier and suivre is not None and (instant < fin or checkpoint is None):
                suivre(instant, valeurs.numpy(), perf_counter() - chrono)

    resultat = etat_sauvegarde(fin, valeurs, predictions)
    if checkpoint is not None:
        enregistrer(resultat)
        if suivre is not None:
            suivre(fin, valeurs.numpy(), resultat["duree_s"])
    return resultat
