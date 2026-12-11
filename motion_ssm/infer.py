"""Read 64 observed images and forecast a trajectory with the trained model."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .model import AUTONOMOUS, OBSERVED, Conditioner, Motion, Segmenter, image_features


def load_weights(path, device):
    return load_parts(torch.load(path, weights_only=True, map_location=device), device)


def load_parts(state, device):
    parts = Segmenter(), Conditioner(), Motion()
    for name, model in zip(("segmenter", "conditioner", "motion"), parts, strict=True):
        model.to(device).eval().load_state_dict(state[name])
    return parts


@torch.no_grad()
def condition(segmenter, conditioner, observations):
    """Estimate the last state from a batch of 64 grayscale observations."""
    if observations.ndim != 5 or observations.shape[1:3] != (OBSERVED, 1):
        raise ValueError("Expected observations with shape (clips, 64, 1, height, width).")
    features = []
    for images in observations.flatten(0, 1).split(192):
        features.append(image_features(segmenter(images)))
    sequences = torch.cat(features).view(len(observations), OBSERVED, 4)
    positions, direction = conditioner(sequences)
    sign = torch.where(direction > 0, 1., -1.)
    return torch.cat((positions, sign[:, None]), dim=1)


@torch.no_grad()
def rollout(transition, start, seed, steps=AUTONOMOUS):
    rng = torch.Generator(device=start.device).manual_seed(seed)
    noise = torch.randn((steps, len(start), 2), generator=rng, device=start.device)
    states, hits = [], []
    for eps in noise:
        start, hit = transition.step(start, eps)
        states.append(start)
        hits.append(hit)
    return torch.stack(states, dim=1), torch.stack(hits, dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("observations", type=Path, help="NumPy array float32, grayscale 0 to 1, shape (clips, 64, 1, H, W).")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1109)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    segmenter, conditioner, motion = load_weights(args.weights, args.device)
    frames = torch.tensor(np.load(args.observations), device=args.device, dtype=torch.float32)
    state = condition(segmenter, conditioner, frames)
    positions, bounces = rollout(motion, state, args.seed)
    np.savez_compressed(args.output, conditioned=state.cpu().numpy(),
                        forecasts=positions.cpu().numpy(), bounces=bounces.cpu().numpy())


if __name__ == "__main__":
    main()
