"""Load tensor-only snapshots for the two illustrated fits."""

from pathlib import Path

import numpy as np
import torch

from net.reseaux import construire_reseaux


def load(name, checkpoint=None):
    memory, latent = {"reference_100k": (32, 128), "tuned_900k": (128, 256)}[name]
    net = construire_reseaux("cpu", memory=memory, latent=latent)
    if checkpoint:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)[
            "reseaux"
        ]
    else:
        with np.load(Path("records") / (name + ".npz")) as file:
            weights = {
                key: {
                    n: torch.from_numpy(file[key + "/" + n]) for n in block.state_dict()
                }
                for key, block in net.items()
            }
    for key, block in net.items():
        block.load_state_dict(weights[key])
        block.eval()
    return net
