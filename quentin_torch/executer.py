"""Exécuter le notebook Torch et écrire une copie avec ses graphiques."""

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, help="Traiter un préfixe de la vidéo (100 à 9 999 images).")
    parser.add_argument("--appareil", choices=("auto", "cpu", "cuda"), help="Choisir le backend du notebook.")
    parser.add_argument("--lags", type=int, help="Nombre de pas rejoués par le GRU (40 par défaut).")
    parser.add_argument("--wandb-project", help="Projet W&B pour les courbes et les paramètres du filtre.")
    parser.add_argument("--sortie", type=Path, default=ROOT / "results/quentin/moving_agent_torch_execute.ipynb")
    args = parser.parse_args()
    if args.images is not None and not 100 <= args.images <= 9_999:
        parser.error("Le nombre d’images doit être compris entre 100 et 9 999.")
    if args.lags is not None and args.lags < 1:
        parser.error("Le nombre de lags doit être positif.")
    if args.images is not None:
        os.environ["QUENTIN_IMAGES"] = str(args.images)
    if args.appareil is not None:
        os.environ["QUENTIN_APPAREIL"] = args.appareil
    if args.lags is not None:
        os.environ["QUENTIN_LAGS"] = str(args.lags)
    if args.wandb_project is not None:
        os.environ["WANDB_PROJECT"] = args.wandb_project

    source = ROOT / "moving_agent_torch.ipynb"
    notebook = nbformat.read(source, as_version=4)

    def suivi_cellule(cell_index, **_):
        print(f"Cellule {cell_index + 1}/{len(notebook.cells)}", flush=True)

    client = NotebookClient(notebook, kernel_name="python3", timeout=None,
                            resources={"metadata": {"path": str(ROOT)}}, on_cell_start=suivi_cellule)
    client.execute()
    args.sortie.parent.mkdir(exist_ok=True, parents=True)
    nbformat.write(notebook, args.sortie)
    print(f"Notebook exécuté : {args.sortie}", flush=True)


if __name__ == "__main__":
    main()
