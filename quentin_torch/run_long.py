"""Lancer OVSMC sur la vidéo longue de Quentin, avec reprise sur checkpoint."""

import argparse
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import wandb

from . import copier_reseaux, entrainer, restaurer_reseaux, sauvegarder
from .donnees import ECART_TYPE, generer_video
from .haute_resolution import (
    DisqueSousPixels, FenetresRendues, VideoHauteResolution, adapter_reseaux, diagnostics_compacts,
    poids_haute_resolution, score_par_surface,
)
from .reseaux import construire_reseaux
from .suivi_wandb import MESURES, PROJET, configuration, suivi_wandb


ROOT = Path(__file__).resolve().parents[1]
JALONS = {1000, 10000, 25000, 50000, 100000, 200000}


def executer(args, appareil, entite, dossier):
    objectif = args.arreter_apres or args.images
    chemin_checkpoint = dossier / "checkpoint.pt"
    chemin_config = dossier / "execution.json"
    parametres = configuration(args.images, appareil, args.lags)
    parametres["graine_video"] = args.graine_video
    parametres["taux_adam"] = args.taux_adam
    taux_premiere_convolution = None
    if args.reference_pas_encodeur:
        taux_premiere_convolution = args.taux_adam * (args.reference_pas_encodeur / args.resolution) ** 2
        parametres["taux_premiere_convolution"] = taux_premiere_convolution
    if args.initialiser_depuis:
        with args.initialiser_depuis.open("rb") as source:
            parametres["poids_initiaux_32_sha256"] = file_digest(source, "sha256").hexdigest()
    parametres.update(projet=args.projet, entite=entite, graphe_cuda=appareil == "cuda" and not args.sans_graphe,
                      intervalle_checkpoint=args.checkpoint_toutes)
    grand_format = args.resolution > 32
    compact = args.resolution >= 2048 or args.disque
    if grand_format:
        parametres.update(resolution=args.resolution, precision="bf16_convolutions_fp32_filtre", architecture="sous_pixels",
                          vraisemblance="par_surface_reference_32", compiler_score=args.compiler_score)
    if compact:
        parametres.update(disposition="sous_pixels_bf16", compiler_score=True)
    if args.disque:
        parametres.update(agent=f"disque_diametre_{100 * args.diametre:g}pct", encodage="convolution_creuse")
    if args.poids_disque != 1:
        parametres["poids_disque"] = args.poids_disque
    if args.bruit != ECART_TYPE:
        parametres["bruit"] = args.bruit
    if args.anglais:
        parametres["langue_wandb"] = "en"
    if appareil == "cpu":
        torch.set_num_threads(args.threads)
        parametres["threads_cpu"] = args.threads
    mode = "offline" if args.hors_ligne else "online"
    parametres["mode_wandb"] = mode
    if chemin_config.exists():
        config = json.loads(chemin_config.read_text())
        if config["parametres"] != parametres:
            raise ValueError("Ce dossier correspond à une autre configuration. Choisir un nouveau --dossier.")
    else:
        config = dict(parametres=parametres, identifiant=uuid4().hex[:12])
        temporaire = chemin_config.with_suffix(".json.tmp")
        temporaire.write_text(json.dumps(config, indent=2) + "\n")
        temporaire.replace(chemin_config)

    reprise = torch.load(chemin_checkpoint, weights_only=True, map_location="cpu") if chemin_checkpoint.exists() else None
    if reprise and reprise["prochain_instant"] > objectif:
        raise ValueError("Le checkpoint dépasse déjà l'instant demandé.")
    graine_video = parametres["graine_video"]
    erreur_observation = rendre_predictions = rendu = rendre_image = None
    if grand_format:
        video = VideoHauteResolution(args.images, args.resolution, graine_video, disque=args.disque,
                                     diametre=args.diametre, bruit=args.bruit)
        images = video.bornes
        if args.disque:
            rendu = DisqueSousPixels(video, appareil)
            rendre_image = rendu.image

        def rendre_video(bornes, appareil):
            if rendu is not None:
                return torch.as_tensor(bornes, device=appareil)
            return FenetresRendues(bornes, video, args.lags, appareil, compact=compact)
        if compact:
            score_observation, erreur_observation, rendre_predictions = diagnostics_compacts(args.resolution, args.poids_disque)
        else:
            score_observation = score_par_surface(args.resolution, args.compiler_score)
    else:
        video = images = generer_video(args.images, graine=graine_video, bruit=args.bruit)
        rendre_video = score_observation = None
    with suivi_wandb(args.projet, dossier, parametres, entite=entite, identifiant=config["identifiant"],
                    mode=mode, video=video, anglais=args.anglais) as journal:
        def suivre(etat):
            instant = etat["prochain_instant"]
            if grand_format and (instant in JALONS or instant == objectif):
                poids = dossier / f"poids-{instant:06d}.pt"
                if not poids.exists():
                    sauvegarder(etat["reseaux"], poids)
            mesures = etat["mesures"].numpy()
            temps = etat["duree_cumulee_s"]
            journal(mesures, temps, checkpoint=etat)
            print(f"{instant}/{args.images} images | ESS {mesures[-1, 2]:.2f}/20 | "
                  f"erreur {mesures[-1, 3]:.5f} | {temps:.1f} s", flush=True)

        if reprise:
            print(f"Reprise à {reprise['prochain_instant']}/{args.images} images.", flush=True)
            suivre(reprise)

        if reprise and reprise["prochain_instant"] == objectif:
            resultat = reprise
        else:
            torch.manual_seed(parametres["graine_filtre"])
            reseaux = construire_reseaux(appareil)
            if grand_format:
                adapter_reseaux(reseaux, args.resolution, appareil, compact=compact, rendu=rendu)
            if args.initialiser_depuis and not reprise:
                base = torch.load(args.initialiser_depuis, weights_only=True, map_location="cpu")
                restaurer_reseaux(reseaux, poids_haute_resolution(base["reseaux"], args.resolution))
                sauvegarder(copier_reseaux(reseaux), dossier / "poids-000000.pt")
            resultat = entrainer(reseaux, images, nombre_images=objectif, longueur_fenetre=args.lags,
                                 reprise=reprise, apres_checkpoint=suivre,
                                 graphe_cuda=parametres["graphe_cuda"], checkpoint=chemin_checkpoint,
                                 intervalle_checkpoint=args.checkpoint_toutes, rendre_video=rendre_video,
                                 score_observation=score_observation, erreur_observation=erreur_observation,
                                 rendre_predictions=rendre_predictions, rendre_image=rendre_image,
                                 taux_adam=args.taux_adam, taux_premiere_convolution=taux_premiere_convolution)

        np.savetxt(dossier / "suivi.csv", resultat["mesures"].numpy(), delimiter=",",
                   header=",".join(MESURES), comments="")
        print(f"{objectif} images sur {appareil} en {resultat['duree_cumulee_s']:.1f} s. Résultats : {dossier}",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=100_000)
    parser.add_argument("--arreter-apres", type=int, help="Enregistrer un checkpoint intermédiaire puis arrêter.")
    parser.add_argument("--initialiser-depuis", type=Path, help="Transférer un entraînement 32 × 32 en haute résolution.")
    parser.add_argument("--taux-adam", type=float, default=1e-4)
    parser.add_argument("--reference-pas-encodeur", type=int,
                        help="Résolution de référence pour normaliser le pas de la première convolution.")
    parser.add_argument("--lags", type=int, default=40)
    parser.add_argument("--resolution", type=int, choices=(32, 64, 128, 256, 512, 1024, 2048), default=32)
    parser.add_argument("--compiler-score", action="store_true", help="Compiler le score par pixel pour la haute résolution.")
    parser.add_argument("--disque", action="store_true", help="Utiliser un petit disque avec la dynamique de Quentin.")
    parser.add_argument("--diametre", type=float, default=.05, help="Diamètre du disque en fraction du cadre.")
    parser.add_argument("--poids-disque", type=float, default=1., help="Poids du premier plan dans le score normalisé.")
    parser.add_argument("--bruit", type=float, default=ECART_TYPE, help="Écart-type de l'innovation du simulateur.")
    parser.add_argument("--graine-video", type=int, default=42)
    parser.add_argument("--appareil", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sans-graphe", action="store_true", help="Sur CUDA, exécuter sans capture de graphe.")
    parser.add_argument("--checkpoint-toutes", type=int, default=1000, metavar="IMAGES")
    parser.add_argument("--dossier", type=Path)
    parser.add_argument("--projet", default=PROJET)
    parser.add_argument("--entite", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--hors-ligne", action="store_true", help="Enregistrer dans un journal W&B local.")
    parser.add_argument("--anglais", action="store_true", help="Publier les courbes W&B en anglais.")
    parser.add_argument("--verifier", action="store_true", help="Contrôler la destination et l’appareil.")
    args = parser.parse_args()
    if args.images < 2 or min(args.lags, args.threads, args.checkpoint_toutes) < 1:
        parser.error("Il faut au moins deux images et des valeurs positives pour les autres réglages.")
    if args.arreter_apres is not None and not 2 <= args.arreter_apres <= args.images:
        parser.error("--arreter-apres doit être compris entre 2 et le nombre total d'images.")
    if args.compiler_score and args.resolution == 32:
        parser.error("--compiler-score est réservé à la haute résolution.")
    if args.initialiser_depuis and (args.resolution == 32 or not args.initialiser_depuis.is_file()):
        parser.error("--initialiser-depuis nécessite un checkpoint existant et une résolution supérieure à 32.")
    if not np.isfinite(args.taux_adam) or args.taux_adam <= 0:
        parser.error("--taux-adam doit être strictement positif et fini.")
    if args.reference_pas_encodeur is not None and (args.resolution == 32 or args.reference_pas_encodeur < 1):
        parser.error("Le pas sous-pixel nécessite une résolution de référence positive et une sortie haute résolution.")
    if args.disque and args.resolution < 256:
        parser.error("--disque utilise le rendu sous-pixels à partir de 256 × 256.")
    if not 0 < args.diametre <= .2 or not 1 <= args.poids_disque <= 100:
        parser.error("Le diamètre doit être dans (0, 0.2] et le poids dans [1, 100].")
    if not 0 <= args.bruit <= .2:
        parser.error("Le bruit doit être compris entre 0 et 0.2.")
    if not args.disque and (args.diametre != .05 or args.poids_disque != 1):
        parser.error("--diametre et --poids-disque exigent --disque.")
    if args.anglais and args.resolution == 32:
        parser.error("--anglais est disponible pour les runs haute résolution.")

    cuda = args.appareil != "cpu" and torch.cuda.is_available()
    if args.appareil == "cuda" and not cuda:
        parser.error("CUDA indisponible. Vérifier le pilote NVIDIA avec nvidia-smi.")
    appareil = "cuda" if cuda else "cpu"
    if args.resolution > 32 and (not cuda or not torch.cuda.is_bf16_supported()):
        parser.error("La haute résolution requiert un GPU CUDA compatible BF16.")
    entite = args.entite
    if not args.hors_ligne:
        try:
            projet = wandb.Api(timeout=15).project(args.projet, entite)
            identifiant_projet = projet.id
        except (wandb.Error, ValueError) as erreur:
            parser.error(f"Projet W&B inaccessible. Vérifier wandb login --verify et --entite. {erreur}")
        print(f"Projet W&B {projet.url} ({identifiant_projet})", flush=True)
        entite = projet.entity
    print(f"{args.images} images de {args.resolution} × {args.resolution}, {args.lags} lags, appareil {appareil}, "
          f"checkpoint toutes les {args.checkpoint_toutes} images.", flush=True)
    if args.verifier:
        return

    suffixe = "" if args.resolution == 32 else f"-{args.resolution}"
    if args.disque:
        suffixe += "-disk"
    dossier = ROOT / (args.dossier or Path(f"results/quentin/long-{args.images}-lag{args.lags}{suffixe}"))
    dossier.mkdir(parents=True, exist_ok=True)
    with (dossier / ".entrainement.lock").open("a") as verrou:
        try:
            fcntl.flock(verrou, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Un entraînement utilise déjà {dossier}.")
        executer(args, appareil, entite, dossier)


if __name__ == "__main__":
    main()
