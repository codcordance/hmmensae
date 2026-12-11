"""Journaliser les courbes Torch de Quentin dans Weights & Biases."""

import argparse
from contextlib import contextmanager
import csv
import netrc
import os
from pathlib import Path
from time import sleep
from urllib.parse import urlsplit


MESURES = ("perte_proposition", "perte_modele", "ess", "erreur_visible")
PROJET = "hmmensae"

GROUPES_EN = {"lissage_100": "rolling_100", "lissage_1000": "rolling_1000", "bloc": "window", "images": "media"}
MESURES_EN = {
    "image": "frame", "perte_proposition": "proposal_loss", "perte_modele": "model_loss", "ess": "ess",
    "erreur_visible": "visible_pixel_mse", "lags_effectifs": "effective_lags", "ess_relatif": "relative_ess",
    "pixels_agent_visibles": "visible_agent_pixels", "duree_s": "elapsed_seconds", "images_par_s": "frames_per_second",
    "ess_mediane": "ess_median", "fraction_ess_sous_demi_N": "fraction_ess_below_half", "erreur_visible_p90": "visible_mse_p90",
    "fraction_agent_visible": "fraction_agent_visible", "erreur_agent_visible": "mse_agent_visible",
    "erreur_agent_occulte": "mse_agent_occluded",
}


def anglais_metriques(mesures):
    anglais = {}
    for cle, valeur in mesures.items():
        groupe, nom = cle.split("/", 1)
        anglais[f"{GROUPES_EN.get(groupe, groupe)}/{MESURES_EN.get(nom, nom)}"] = valeur
    return anglais


def configuration(images, appareil, lags, N=20, L=5):
    return dict(framework="pytorch", precision="float32", appareil=appareil, images=images,
                longueur_fenetre=lags, particules_modele=N, particules_proposition=L,
                latent=128, gru=32, taux_adam=1e-4, graine_video=42, graine_filtre=42)


def mode_wandb(base_url):
    mode = os.environ.get("WANDB_MODE")
    if mode:
        return mode
    if os.environ.get("WANDB_API_KEY"):
        return "online"
    try:
        connecte = netrc.netrc().authenticators(urlsplit(base_url).hostname) is not None
    except (OSError, netrc.NetrcParseError):
        connecte = False
    return "online" if connecte else "offline"


@contextmanager
def suivi_wandb(projet, dossier, parametres, *, entite=None, identifiant=None, mode=None, video=None, anglais=False):
    if not projet:
        yield lambda mesures, duree=None, checkpoint=None: None
        return
    import wandb

    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    settings = wandb.Settings(disable_code=True, disable_git=True, save_code=False, console="off")
    mode = mode or mode_wandb(settings.base_url)
    lags = parametres["longueur_fenetre"]
    N = parametres["particules_modele"]
    nom = f"torch-lag{lags}-{parametres['appareil']}-{dossier.name}"
    if anglais:
        nom = f"OVSMC · {parametres['images']:,} frames · {parametres['resolution']} px · {lags} lags"
        config = dict(framework="PyTorch", device=parametres["appareil"], training_frames=parametres["images"],
                      resolution=parametres["resolution"], history_lags=lags, model_particles=N,
                      proposal_particles=parametres["particules_proposition"], latent_size=parametres["latent"],
                      gru_size=parametres["gru"], optimizer="fused Adam", learning_rate=parametres["taux_adam"],
                      initialization=("32-pixel checkpoint" if "poids_initiaux_32_sha256" in parametres else "fresh weights"),
                      simulation_seed=parametres["graine_video"],
                      filter_seed=parametres["graine_filtre"], cuda_graph=parametres["graphe_cuda"],
                      precision="BF16 convolutions, FP32 particle filter and pixel score",
                      renderer=parametres.get("agent", "Original agent"),
                      first_convolution_learning_rate=parametres.get("taux_premiere_convolution", parametres["taux_adam"]),
                      foreground_weight=parametres.get("poids_disque", 1),
                      compiled_pixel_score=parametres["compiler_score"], checkpoint_interval=parametres["intervalle_checkpoint"])
    else:
        config = parametres
    with wandb.init(project=projet, entity=entite, id=identifiant, dir=str(dossier), name=nom,
                    config=config, settings=settings, mode=mode,
                    resume="allow" if identifiant and mode == "online" else None) as run:
        etape = "train/frame" if anglais else "train/image"
        run.define_metric(etape)
        run.define_metric("train/*", step_metric=etape)
        if video is not None:
            from .diagnostics import bilan_bloc, diagnostic_visuel, lissage

            for groupe in ("lissage_100", "lissage_1000", "bloc", "images"):
                groupe = GROUPES_EN[groupe] if anglais else groupe
                run.define_metric(f"{groupe}/*", step_metric=etape)
        position = max(0, run.step - 1)

        def ajouter(mesures, duree=None, checkpoint=None):
            nonlocal position
            if len(mesures) <= position:
                return
            if video is not None:
                pixels, bilan = bilan_bloc(mesures, video, position, N, parametres["intervalle_checkpoint"])
                lissages = {fenetre: lissage(mesures, position, fenetre) for fenetre in (100, 1000)}
                if checkpoint is not None:
                    image = video.image(len(mesures)) if hasattr(video, "image") else video[len(mesures), :, :, 0]
                    cote = checkpoint["predictions"].shape[-1]
                    if cote != image.shape[0]:
                        pas = image.shape[0] // cote
                        image = image.reshape(cote, pas, cote, pas).mean(axis=(1, 3))
                    legende = "Filtered reconstruction at frame" if anglais else "Reconstruction filtrée à l’image"
                    bilan["images/reconstruction"] = wandb.Image(diagnostic_visuel(image, checkpoint, anglais=anglais),
                                                                  caption=f"{legende} {len(mesures) + 1}")
            for t, valeurs in enumerate(mesures[position:], start=position + 1):
                diagnostics = {f"train/{cle}": float(valeur) for cle, valeur in zip(MESURES, valeurs, strict=True)}
                diagnostics.update({
                    "train/image": t + 1,
                    "train/lags_effectifs": min(t, lags),
                    "train/ess_relatif": diagnostics["train/ess"] / N,
                })
                if video is not None:
                    indice = t - position - 1
                    diagnostics["train/pixels_agent_visibles"] = int(pixels[indice])
                    for fenetre, tableau in lissages.items():
                        diagnostics.update({f"lissage_{fenetre}/{cle}": float(valeur)
                                            for cle, valeur in zip(MESURES, tableau[indice], strict=True)})
                    if t == len(mesures):
                        diagnostics.update(bilan)
                if duree is not None and t == len(mesures):
                    diagnostics["train/duree_s"] = duree
                    diagnostics["train/images_par_s"] = t / duree
                run.log(anglais_metriques(diagnostics) if anglais else diagnostics, step=t, commit=True)
            position = len(mesures)
            run.summary["processed_frames" if anglais else "images_traitees"] = position + 1

        yield ajouter


def main():
    """Reprendre les métriques du CSV d’un entraînement déjà lancé."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--projet", default=PROJET)
    parser.add_argument("--lags", type=int, default=40)
    parser.add_argument("--appareil", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--attendre-images", type=int, help="Suivre le fichier jusqu’à ce nombre d’images.")
    args = parser.parse_args()
    if args.lags < 1 or (args.attendre_images is not None and args.attendre_images < 2):
        parser.error("Choisir une fenêtre positive et au moins deux images.")

    def lire():
        with args.csv.open(newline="") as stream:
            return [tuple(float(ligne[cle]) for cle in MESURES) for ligne in csv.DictReader(stream)]

    mesures = lire()
    cible = args.attendre_images or len(mesures) + 1
    reglages = configuration(cible, args.appareil, args.lags)
    position = 0
    with suivi_wandb(args.projet, args.csv.parent, reglages) as ajouter:
        while True:
            if len(mesures) > position:
                ajouter(mesures)
                position = len(mesures)
                print(f"W&B · {position} mises à jour journalisées", flush=True)
            if position + 1 >= cible:
                break
            sleep(5)
            mesures = lire()


if __name__ == "__main__":
    main()
