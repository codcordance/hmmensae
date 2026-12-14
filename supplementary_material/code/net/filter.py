"""Online variational SMC with a sliding GRU history.

Shape suffixes: N particles, L proposal draws, K either population, T history,
H recurrent units, D latent dimensions, E encoded features, C/Y/X image axes.
"""

import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .keras import KerasAdam
from .resampling import ancetres


def image_torch(images, appareil):
    """Convertir les images NumPy NHWC vers la forme NCHW des convolutions."""
    return (
        torch.as_tensor(images, dtype=torch.float32, device=appareil)
        .permute(0, 3, 1, 2)
        .contiguous(memory_format=torch.channels_last)
    )


def log_densite_normale(x, mu, sigma):
    return (
        -0.5 * (math.log(2 * math.pi) + 2 * sigma.log() + ((x - mu) / sigma).square())
    ).sum(dim=-1)


def score_pixels(y, logits_KCYX):
    return -F.binary_cross_entropy_with_logits(
        logits_KCYX, y.expand_as(logits_KCYX), reduction="none"
    ).sum(dim=(1, 2, 3))


def rejouer_memoire(gru, transformation_latente, h, x, codes_TE):
    x_transforme = transformation_latente(x)
    entrees = torch.cat((x_transforme, codes_TE.expand(len(x), -1, -1)), dim=-1)
    return gru(entrees, h.unsqueeze(0).contiguous())[0]


def parametres_transition(reseaux, h):
    a = reseaux["transition_commune"](h)
    return reseaux["transition_mu"](a), reseaux["transition_sigma"](a)


def proposer(reseaux, h, encodage):
    entree = torch.cat((encodage.expand(len(h), -1), h), dim=-1)
    a = reseaux["proposition2"](reseaux["proposition1"](entree))
    return reseaux["proposition_mu"](a), reseaux["proposition_sigma"](a)


def encode(module, frames_TCYX, bf16):
    """Use mixed precision only inside the CNN encoder. Restore FP32 before the GRU."""
    if not bf16:
        return module(frames_TCYX)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        return module(frames_TCYX).float()


def poids_proposes(reseaux, image, encodage, h, bruit):
    mu_q_KD, sigma_q_KD = proposer(reseaux, h, encodage)
    x = mu_q_KD + sigma_q_KD * bruit
    mu_p_KD, sigma_p_KD = parametres_transition(reseaux, h)
    entree = torch.cat((reseaux["transformation_latente"](x), h), dim=-1)
    logits_KCYX = reseaux["decodeur"](entree)
    score = score_pixels(image, logits_KCYX)
    log_poids = (
        score
        + log_densite_normale(x, mu_p_KD, sigma_p_KD)
        - log_densite_normale(x, mu_q_KD, sigma_q_KD)
    )
    return x, log_poids, logits_KCYX


def copier_reseaux(reseaux):
    return {
        nom: {
            cle: valeur.detach().cpu().clone()
            for cle, valeur in reseau.state_dict().items()
        }
        for nom, reseau in reseaux.items()
    }


def restaurer_reseaux(reseaux, poids):
    for nom, reseau in reseaux.items():
        reseau.load_state_dict(poids[nom])


def load_checkpoint(nets, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    restaurer_reseaux(nets, state["reseaux"])
    return state


def sauvegarder(resultat, chemin):
    chemin = Path(chemin)
    chemin.parent.mkdir(exist_ok=True, parents=True)
    temporaire = chemin.with_suffix(chemin.suffix + ".tmp")
    torch.save(resultat, temporaire)
    temporaire.replace(chemin)


def entrainer(
    reseaux,
    images,
    *,
    mode="gruq",
    resampling="systematic",
    nombre_images=None,
    N=20,
    L=5,
    longueur_fenetre=40,
    graine=42,
    reprise=None,
    suivre=None,
    intervalle=250,
    graphe_cuda=True,
    checkpoint=None,
    intervalle_checkpoint=1000,
    taux_adam=1e-4,
    bf16=False,
):
    """Parcourir les images dans l’ordre, avec deux mises à jour Adam par image."""
    if min(intervalle, intervalle_checkpoint, N, L, longueur_fenetre) < 1:
        raise ValueError(
            "Les tailles du filtre et l'intervalle de suivi doivent être positifs."
        )
    fin = len(images) if nombre_images is None else nombre_images
    if not 2 <= fin <= len(images):
        raise ValueError(
            "Le nombre d'images doit être compris entre 2 et la taille de la vidéo."
        )
    appareil = next(reseaux["encodeur"].parameters()).device
    video = image_torch(images[:fin], appareil).to(
        next(reseaux["encodeur"].parameters()).dtype
    )
    empreinte = hashlib.sha256(np.ascontiguousarray(images).view(np.uint8)).hexdigest()
    alea = torch.Generator(device=appareil).manual_seed(graine)
    encodeur = reseaux["encodeur"].eval()
    reseaux["decodeur"].eval()
    gru = reseaux["gru"].train()
    transform = reseaux["transformation_latente"]
    taille_h = gru.hidden_size
    taille_x = reseaux["transition_mu"].out_features
    noms_proposition = (
        "encodeur",
        "proposition1",
        "proposition2",
        "proposition_mu",
        "proposition_sigma",
        "gru",
    )
    noms_modele = (
        "transition_commune",
        "transition_mu",
        "transition_sigma",
        "transformation_latente",
        "decodeur",
    )
    assert mode in ("bootstrap", "noresample", "grup", "gruq")
    if mode == "grup":
        noms_proposition = noms_proposition[:-1]
        noms_modele += ("gru",)
    if mode == "bootstrap":
        # No q network. Train image features and recurrence through the generative step.
        noms_proposition = ()
        noms_modele += ("gru", "encodeur")
    params_q, params_p = (
        tuple(p for nom in groupe for p in reseaux[nom].parameters())
        for groupe in (noms_proposition, noms_modele)
    )
    cuda = appareil.type == "cuda"
    shared = {
        id(p)
        for name in ("transition_commune", "proposition1", "proposition2")
        for p in reseaux[name].parameters()
    }
    optim_q = KerasAdam(params_q, shared, taux_adam) if params_q else None
    optim_p = KerasAdam(params_p, shared, taux_adam)
    reglages = (N, L, longueur_fenetre, empreinte, appareil.type)
    if bf16:
        reglages += ("encoder",)
    mesures_T4 = torch.empty((fin - 1, 4), device=appareil)

    def propose(image, code, h, noise):
        if mode != "bootstrap":
            return poids_proposes(reseaux, image, code, h, noise)
        mu, sigma = parametres_transition(reseaux, h)
        z = mu + sigma * noise
        logits = reseaux["decodeur"](torch.cat([transform(z), h], 1))
        return z, score_pixels(image, logits), logits

    if reprise is None:
        debut = 1
        with torch.no_grad():
            h = torch.randn((N, taille_h), generator=alea, device=appareil).to(
                video.dtype
            )
            bruit = torch.randn((N, taille_x), generator=alea, device=appareil).to(
                video.dtype
            )
            image = video[:1]
            x, log_poids, _ = propose(image, encode(encodeur, image, bf16), h, bruit)
        etat = (h, x[:, None, :], log_poids)
    else:
        if tuple(reprise["reglages"]) != reglages:
            raise ValueError(
                "La reprise doit utiliser la même vidéo, les mêmes particules et le même backend."
            )
        debut = reprise["prochain_instant"]
        if not 1 <= debut < fin:
            raise ValueError(
                "La reprise doit ajouter des images à la fenêtre déjà traitée."
            )
        restaurer_reseaux(reseaux, reprise["reseaux"])
        if reprise["resampling"] != resampling or reprise["mode"] != mode:
            raise ValueError("Incompatible checkpoint")
        if optim_q:
            optim_q.load_state_dict(reprise["optimiseur_proposition"])
        optim_p.load_state_dict(reprise["optimiseur_modele"])
        alea.set_state(reprise["alea"])
        etat = tuple(valeur.to(appareil) for valeur in reprise["etat"])
        mesures_T4[: debut - 1].copy_(reprise["mesures"])

    def memoire(h, x, indices, codes_TE):
        return rejouer_memoire(gru, transform, h[indices], x[indices], codes_TE)

    def mettre_a_jour(perte, groupe, optimiseur):
        gradients = list(torch.autograd.grad(perte, groupe))
        for i, (parametre, gradient) in enumerate(zip(groupe, gradients, strict=True)):
            # cuDNN peut renvoyer un gradient NCHW pour un poids channels-last.
            if cuda and gradient.stride() != parametre.stride():
                gradient = gradient.new_empty_strided(
                    parametre.shape, parametre.stride()
                ).copy_(gradient)
            gradients[i] = gradient
        optimiseur.step(gradients)

    def une_image(etat, fenetre_TCYX, pleine):
        """State shapes are [N,H], [N,T,D] and [N]. Only the last frame is new."""
        h, x, log_poids = etat
        image = fenetre_TCYX[-1:]

        # 1. SÉLECTIONNER L ANCÊTRES POUR LA PROPOSITION
        if mode == "bootstrap":
            perte_q = image.new_zeros(())
        else:
            if mode == "noresample":
                # Uniform subset without replacement for the auxiliary gradient only.
                selection_L = torch.rand(N, device=appareil, generator=alea).argsort()[
                    :L
                ]
            else:
                selection_L = ancetres(log_poids, L, alea, resampling)
            codes_TE = encode(encodeur, fenetre_TCYX, bf16)
            sequence_LTH = memoire(h, x, selection_L, codes_TE[:-1])
            bruit_LD = torch.randn((L, taille_x), generator=alea, device=appareil).to(
                video.dtype
            )
            _, scores_L, _ = poids_proposes(
                reseaux, image, codes_TE[-1:], sequence_LTH[:, -1], bruit_LD
            )
            if mode == "noresample":
                scores_L = (
                    scores_L + log_poids[selection_L].log_softmax(0) + math.log(L)
                )
            perte_q = math.log(L) - scores_L.logsumexp(0)

            # 2. METTRE À JOUR LA PROPOSITION
            mettre_a_jour(perte_q, params_q, optim_q)

        # 3. SÉLECTIONNER N ANCÊTRES DANS LA POPULATION PRÉCÉDENTE
        selection_N = (
            torch.arange(N, device=appareil)
            if mode == "noresample"
            else ancetres(log_poids, N, alea, resampling)
        )
        # La proposition utilise maintenant ses paramètres mis à jour à l'étape 2
        with torch.set_grad_enabled(mode == "bootstrap"):
            codes_TE = encode(encodeur, fenetre_TCYX, bf16)

        # 4. CALCULER LA PERTE ET LES GRADIENTS DU MODÈLE
        sequence_NTH = memoire(h, x, selection_N, codes_TE[:-1])
        bruit_ND = torch.randn((N, taille_x), generator=alea, device=appareil).to(
            video.dtype
        )
        nouveaux_ND, scores_N, logits_KCYX = propose(
            image, codes_TE[-1:], sequence_NTH[:, -1], bruit_ND
        )
        if mode == "noresample":
            # SIS carries the normalized previous weights, unlike ordinary SMC.
            scores_N = scores_N + log_poids.log_softmax(0) + math.log(N)
        perte_p = math.log(N) - scores_N.logsumexp(0)

        # 5. PRÉPARER LE DÉPLACEMENT DE LA FENÊTRE
        bord_NH = sequence_NTH[:, 0].detach() if pleine else h[selection_N]

        # 6. METTRE À JOUR LE MODÈLE
        mettre_a_jour(perte_p, params_p, optim_p)

        # 7. CONSERVER LE NOUVEL ÉTAT DU FILTRE
        with torch.no_grad():
            historique_NTD = torch.cat((x[selection_N], nouveaux_ND[:, None]), dim=1)[
                :, -longueur_fenetre:
            ]
            poids = scores_N.softmax(0)
            ess = poids.square().sum().reciprocal()
            predictions_NCYX = logits_KCYX.sigmoid()
            moyenne = (poids[:, None, None, None] * predictions_NCYX).sum(0)
            # Diagnostic only. The training likelihood uses every pixel.
            visible = image[0] != 0.5
            erreur = (
                (moyenne - image[0]).square() * visible
            ).sum() / visible.sum().clamp_min(1)
            suivi = torch.stack((perte_q, perte_p, ess, erreur))
        return (bord_NH, historique_NTD, scores_N.detach()), suivi, predictions_NCYX

    chrono = perf_counter()
    duree_precedente = (
        reprise.get("duree_cumulee_s", reprise["duree_s"]) if reprise else 0.0
    )
    timings = list(reprise.get("timings", [])) if reprise else []

    def etat_sauvegarde(instant, valeurs, predictions_NCYX):
        duree = perf_counter() - chrono
        return {
            "version": 2,
            "reglages": reglages,
            "resampling": resampling,
            "mode": mode,
            "prochain_instant": instant,
            "reseaux": copier_reseaux(reseaux),
            "etat": tuple(valeur.detach().cpu() for valeur in etat),
            "optimiseur_proposition": optim_q.state_dict() if optim_q else None,
            "optimiseur_modele": optim_p.state_dict(),
            "alea": alea.get_state(),
            "mesures": valeurs.clone(),
            "predictions": predictions_NCYX.detach().cpu(),
            "duree_s": duree,
            "timings": timings.copy(),
            "duree_cumulee_s": duree_precedente + duree,
        }

    def enregistrer(resultat):
        sauvegarder(resultat, checkpoint)
        t = resultat["prochain_instant"]
        if t in (1000, 2500, 5000) or t % 10000 == 0:
            sauvegarder(
                dict(
                    version=2,
                    reseaux=resultat["reseaux"],
                    elapsed=resultat["duree_s"],
                    frames=t,
                ),
                Path(checkpoint).with_name(f"s{t}.pt"),
            )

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
        fenetre_TCYX = video[max(0, t - longueur_fenetre) : t + 1]
        if capturer and t == pas_capture:
            etat_fixe = tuple(valeur.contiguous().clone() for valeur in etat)
            fenetre_fixe = fenetre_TCYX.clone(memory_format=torch.channels_last)
            graphe = torch.cuda.CUDAGraph()
            graphe.register_generator_state(alea)
            with torch.cuda.graph(graphe, stream=flux_capture):
                suivant, suivi_fixe, predictions_fixes = une_image(
                    etat_fixe, fenetre_fixe, True
                )
                for destination, valeur in zip(etat_fixe, suivant, strict=True):
                    destination.copy_(valeur)
        if capturer and premier_pas_fixe <= t < pas_capture:
            flux_capture.wait_stream(flux_principal)
            with torch.cuda.stream(flux_capture):
                etat, suivi, predictions_NCYX = une_image(etat, fenetre_TCYX, pleine)
            flux_principal.wait_stream(flux_capture)
        elif graphe is None:
            etat, suivi, predictions_NCYX = une_image(etat, fenetre_TCYX, pleine)
        else:
            fenetre_fixe.copy_(fenetre_TCYX)
            graphe.replay()
            etat, suivi, predictions_NCYX = etat_fixe, suivi_fixe, predictions_fixes
        mesures_T4[t - 1].copy_(suivi)

        # Transférer les métriques par blocs pour éviter une synchronisation à chaque image.
        instant = t + 1
        publier = instant % intervalle == 0 or instant == fin
        sauvegarde_periodique = (
            checkpoint is not None
            and (instant in (1000, 2500, 5000) or instant % intervalle_checkpoint == 0)
            and instant < fin
        )
        if publier or sauvegarde_periodique:
            valeurs = mesures_T4[:t].cpu()
            timings.append((t, duree_precedente + perf_counter() - chrono))
            if not torch.isfinite(valeurs).all():
                raise RuntimeError(f"Perte ou poids non finis avant l'image {instant}.")
            if sauvegarde_periodique:
                enregistrer(etat_sauvegarde(instant, valeurs, predictions_NCYX))
            if publier and suivre is not None and (instant < fin or checkpoint is None):
                suivre(instant, valeurs.numpy(), perf_counter() - chrono)

    resultat = etat_sauvegarde(fin, valeurs, predictions_NCYX)
    if checkpoint is not None:
        enregistrer(resultat)
        if suivre is not None:
            suivre(fin, valeurs.numpy(), resultat["duree_s"])
    return resultat
