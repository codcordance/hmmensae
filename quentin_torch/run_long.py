"""Lancer OVSMC sur la vidéo longue de Quentin, avec reprise sur checkpoint."""

import argparse
import fcntl
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import wandb

from . import entrainer
from .donnees import generer_video
from .reseaux import construire_reseaux
from .suivi_wandb import MESURES, PROJET, configuration, suivi_wandb


ROOT = Path(__file__).resolve().parents[1]


def executer(args, appareil, entite, dossier):
    chemin_checkpoint = dossier / "checkpoint.pt"
    chemin_config = dossier / "execution.json"
    parametres = configuration(args.images, appareil, args.lags)
    parametres.update(projet=args.projet, entite=entite, graphe_cuda=appareil == "cuda" and not args.sans_graphe,
                      intervalle_checkpoint=args.checkpoint_toutes)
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
    video = generer_video(args.images, graine=parametres["graine_video"])
    with suivi_wandb(args.projet, dossier, parametres, entite=entite, identifiant=config["identifiant"],
                    mode=mode, video=video) as journal:
        def suivre(etat):
            instant = etat["prochain_instant"]
            mesures = etat["mesures"].numpy()
            temps = etat["duree_cumulee_s"]
            journal(mesures, temps, checkpoint=etat)
            print(f"{instant}/{args.images} images | ESS {mesures[-1, 2]:.2f}/20 | "
                  f"erreur {mesures[-1, 3]:.5f} | {temps:.1f} s", flush=True)

        if reprise:
            print(f"Reprise à {reprise['prochain_instant']}/{args.images} images.", flush=True)
            suivre(reprise)

        if reprise and reprise["prochain_instant"] == args.images:
            resultat = reprise
        else:
            torch.manual_seed(parametres["graine_filtre"])
            reseaux = construire_reseaux(appareil)
            resultat = entrainer(reseaux, video, longueur_fenetre=args.lags, reprise=reprise, apres_checkpoint=suivre,
                                 graphe_cuda=parametres["graphe_cuda"], checkpoint=chemin_checkpoint,
                                 intervalle_checkpoint=args.checkpoint_toutes)

        np.savetxt(dossier / "suivi.csv", resultat["mesures"].numpy(), delimiter=",",
                   header=",".join(MESURES), comments="")
        print(f"{args.images} images sur {appareil} en {resultat['duree_cumulee_s']:.1f} s. Résultats : {dossier}",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=100_000)
    parser.add_argument("--lags", type=int, default=40)
    parser.add_argument("--appareil", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sans-graphe", action="store_true", help="Sur CUDA, exécuter sans capture de graphe.")
    parser.add_argument("--checkpoint-toutes", type=int, default=1000, metavar="IMAGES")
    parser.add_argument("--dossier", type=Path)
    parser.add_argument("--projet", default=PROJET)
    parser.add_argument("--entite", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--hors-ligne", action="store_true", help="Enregistrer dans un journal W&B local.")
    parser.add_argument("--verifier", action="store_true", help="Contrôler la destination et l’appareil.")
    args = parser.parse_args()
    if args.images < 2 or min(args.lags, args.threads, args.checkpoint_toutes) < 1:
        parser.error("Il faut au moins deux images et des valeurs positives pour les autres réglages.")

    cuda = args.appareil != "cpu" and torch.cuda.is_available()
    if args.appareil == "cuda" and not cuda:
        parser.error("CUDA indisponible. Vérifier le pilote NVIDIA avec nvidia-smi.")
    appareil = "cuda" if cuda else "cpu"
    entite = args.entite
    if not args.hors_ligne:
        try:
            projet = wandb.Api(timeout=15).project(args.projet, entite)
            identifiant_projet = projet.id
        except (wandb.Error, ValueError) as erreur:
            parser.error(f"Projet W&B inaccessible. Vérifier wandb login --verify et --entite. {erreur}")
        print(f"Projet W&B {projet.url} ({identifiant_projet})", flush=True)
        entite = projet.entity
    print(f"{args.images} images, {args.lags} lags, appareil {appareil}, "
          f"checkpoint toutes les {args.checkpoint_toutes} images.", flush=True)
    if args.verifier:
        return

    dossier = ROOT / (args.dossier or Path(f"results/quentin/long-{args.images}-lag{args.lags}"))
    dossier.mkdir(parents=True, exist_ok=True)
    with (dossier / ".entrainement.lock").open("a") as verrou:
        try:
            fcntl.flock(verrou, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Un entraînement utilise déjà {dossier}.")
        executer(args, appareil, entite, dossier)


if __name__ == "__main__":
    main()
