"""Train either optimized Torch recipe and validate autonomous forecasts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from .data import ROOT, VALIDATION_COHORTS, agent_positions, fit_horizontal_centers, fit_horizontal_diffusion, moving_agent
from .forecast import Forecasts, write_results
from .model import MovingAgent
from .spatial import NativeVideo
from .training import STREAMS, train


def input_video(frames, resolution, grid):
    length = frames // STREAMS
    if resolution == 32:
        video, _ = moving_agent(frames, seed=0)
        video = video[:STREAMS * length]
        diffusion = fit_horizontal_diffusion(video)
        observations = torch.as_tensor(video.reshape(STREAMS, length, 32, 32), device="cuda")
        return observations, None, round(diffusion, 6)
    scene = NativeVideo(agent_positions(STREAMS * length, seed=0), resolution)
    mass, center, _ = scene.moments
    columns = center[:, 1]
    visible = (mass >= 20 * scene.scale ** 2) & (columns >= 3) & (columns <= 28)
    diffusion = fit_horizontal_centers(columns[None], visible[None])
    observations = scene.likelihood_cells(grid, device="cuda").reshape(STREAMS, length, -1)
    descriptors = torch.as_tensor(scene.descriptors(), device="cuda").reshape(STREAMS, length, -1)
    return observations, descriptors, round(diffusion, 6)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=("bf16", "fp8"))
    parser.add_argument("--output", type=Path, help="Directory for the checkpoint, trajectories and validation")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--validate", action="store_true", help="Compare autonomous motion on 460 simulator clips")
    parser.add_argument("--cohort", action="append", choices=VALIDATION_COHORTS, help="Validate on the specified cohort")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate existing weights instead of training")
    parser.add_argument("--resolution", type=int, choices=(32, 64, 128, 256, 512, 1024, 2048))
    parser.add_argument("--score-grid", type=int, choices=(32, 64, 128), help="Brightness cells for the pixel likelihood")
    parser.add_argument("--frames", type=int, default=50_000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--native-horizontal", action="store_true", help="Round rendered horizontal positions to native pixels")
    parser.add_argument("--observed", type=int, default=61, help="Number of observed frames in the holdout tests")
    parser.add_argument("--future", type=int, default=87, help="Number of autonomous frames in the holdout tests")
    parser.add_argument("--native-audit", action="store_true", help="Score wall turns directly on the native pixel lattice")
    args = parser.parse_args(argv)
    if args.frames < 2 * STREAMS or args.epochs < 1 or args.future < 5:
        parser.error(f"Use at least {2 * STREAMS} training frames, one epoch and five forecast steps.")
    if args.observed < 1:
        parser.error("Provide at least one observed frame.")
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    if args.precision == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        parser.error("The FP8 recipe needs a GPU with native FP8 matrix multiplication")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("The BF16 recipe needs native BF16 support")

    start = perf_counter()
    output = ROOT / args.output if args.output else ROOT / "results" / "reproduction" / args.precision
    if args.checkpoint is None and (output / "model.pt").exists():
        parser.error(f"Choose a new --output directory, or use --checkpoint {output / 'model.pt'}")

    checkpoint = torch.load(ROOT / args.checkpoint, map_location="cpu", weights_only=True) if args.checkpoint else {}
    resolution = args.resolution or checkpoint.get("resolution", 32)
    grid = args.score_grid or checkpoint.get("score_grid", min(resolution, 64))
    if grid > resolution:
        parser.error("The likelihood grid must fit on the native pixel lattice.")
    if checkpoint and (resolution, grid) != (checkpoint.get("resolution", 32), checkpoint.get("score_grid", 32)):
        parser.error("The checkpoint was trained at a different resolution or likelihood grid.")

    output.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    model = MovingAgent(args.precision, grid).cuda()
    if args.checkpoint is None:
        setup = perf_counter()
        observations, descriptors, diffusion = input_video(args.frames, resolution, grid)
        torch.cuda.synchronize()
        input_seconds = perf_counter() - setup
        used = observations.shape[0] * observations.shape[1]
        trace, elapsed = train(model, observations, args.seed, descriptors=descriptors, epochs=args.epochs)
        temporary = output / "model.pt.tmp"
        checkpoint = dict(model=model.state_dict(), precision=args.precision, seed=args.seed, diffusion=diffusion,
                          trace=trace, elapsed=elapsed, resolution=resolution, score_grid=grid,
                          training_frames=used, epochs=args.epochs)
        torch.save(checkpoint, temporary)
        temporary.replace(output / "model.pt")
        del observations, descriptors
        metadata = dict(resolution=resolution, score_grid=grid, training_frames=used, epochs=args.epochs,
                        precision=args.precision, seed=args.seed, horizontal_diffusion=diffusion,
                        input_seconds=input_seconds, training_seconds=elapsed, seconds_to_checkpoint=perf_counter()-start,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(), trace=trace)
        (output / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"{used} frames at {resolution} × {resolution} | grid {grid} | training {elapsed:.2f} s", flush=True)
    else:
        state = checkpoint.get("model_options", {})
        precision = checkpoint.get("precision", "fp8" if state.get("fp8_dense") else "bf16")
        if args.precision != precision:
            parser.error(f"The checkpoint uses {precision}")
        model.load_state_dict(checkpoint["model"])
        diffusion = checkpoint.get("diffusion", state.get("horizontal_render_diffusion", 0.577421))

    cohorts = tuple(args.cohort or (VALIDATION_COHORTS if args.validate else ()))
    if resolution > 32 or args.native_audit or (args.observed, args.future) != (61, 87) or args.native_horizontal:
        from .native_run import validate_native

        validate_native(model, diffusion, resolution, output, cohorts=cohorts, observed=args.observed, future=args.future,
                        native_horizontal=args.native_horizontal)
    else:
        forecasts = Forecasts(model, diffusion)
        forecasts.save_paper(output / "paper.npz")
        print(f"Saved five trajectories in {perf_counter() - start:.2f} s")
        if cohorts:
            write_results(output / "validation.csv", forecasts.validate(cohorts))


if __name__ == "__main__":
    main()
