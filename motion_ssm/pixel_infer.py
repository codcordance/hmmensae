"""Generate native-resolution grayscale predictions from 64 observed images."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .infer import condition, load_parts, rollout
from .model import AUTONOMOUS
from .pixels import PixelDecoder, pixel_grid


def package(dynamics, decoder, output):
    state = torch.load(dynamics, map_location="cpu", weights_only=True)
    state["decoder"] = torch.load(decoder, map_location="cpu", weights_only=True)
    torch.save(state, output)


@torch.inference_mode()
def predict(weights, observations, output, resolution, num_frames, seed, device):
    parts = torch.load(weights, map_location=device, weights_only=True)
    vision, conditioner, transition = load_parts(parts, device)
    decoder = PixelDecoder().to(device).eval()
    decoder.load_state_dict(parts["decoder"])
    measurements = torch.tensor(np.load(observations), dtype=torch.float32, device=device)
    state = condition(vision, conditioner, measurements)
    path, _ = rollout(transition, state, seed, max(AUTONOMOUS, num_frames))
    grid = pixel_grid(resolution, device)
    result = np.lib.format.open_memmap(output, mode="w+", dtype=np.uint8,
                                       shape=(len(state), num_frames, resolution, resolution))
    for i, positions in enumerate(path[:, :num_frames].unbind(dim=1)):
        frame = decoder(positions, grid)
        result[:, i] = frame.mul(255).round().byte().cpu().numpy()
    result.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resolution", type=int, default=2048)
    parser.add_argument("--frames", type=int, default=AUTONOMOUS)
    parser.add_argument("--seed", type=int, default=60271)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if min(args.resolution, args.frames) <= 0:
        parser.error("Resolution and frame count must be positive.")
    predict(args.weights, args.observations, args.output, args.resolution, args.frames, args.seed, args.device)


if __name__ == "__main__":
    main()
