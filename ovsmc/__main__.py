"""Run either Torch recipe or validate its checkpoint."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from .data import ROOT, VALIDATION_COHORTS, fit_horizontal_diffusion, moving_agent
from .forecast import Forecasts, write_results
from .model import MovingAgent
from .training import STREAMS, train


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=("bf16", "fp8"))
    parser.add_argument("--output", type=Path, help="Directory for the checkpoint, trajectories and validation")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--validate", action="store_true", help="Compare autonomous motion on 460 simulator clips")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate existing weights instead of training")
    args = parser.parse_args(argv)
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
    output.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    model = MovingAgent(args.precision).cuda()
    if args.checkpoint is None:
        video, _ = moving_agent(50_000, seed=0)
        length = len(video) // STREAMS
        video = video[:STREAMS * length]
        diffusion = round(fit_horizontal_diffusion(video), 6)
        segments = torch.as_tensor(video.reshape(STREAMS, length, 32, 32), device="cuda")
        trace, elapsed = train(model, segments, args.seed)
        temporary = output / "model.pt.tmp"
        torch.save(dict(model=model.state_dict(), precision=args.precision, seed=args.seed,
                        diffusion=diffusion, trace=trace, elapsed=elapsed), temporary)
        temporary.replace(output / "model.pt")
        print(f"Training time {elapsed:.2f} s")
    else:
        checkpoint = torch.load(ROOT / args.checkpoint, map_location="cuda", weights_only=True)
        state = checkpoint.get("model_options", {})
        precision = checkpoint.get("precision", "fp8" if state.get("fp8_dense") else "bf16")
        if args.precision != precision:
            parser.error(f"The checkpoint uses {precision}")
        model.load_state_dict(checkpoint["model"])
        diffusion = checkpoint.get("diffusion", state.get("horizontal_render_diffusion", 0.577421))

    forecasts = Forecasts(model, diffusion)
    forecasts.save_paper(output / "paper.npz")
    print(f"Saved five trajectories in {perf_counter() - start:.2f} s")
    if args.validate:
        write_results(output / "validation.csv", forecasts.validate(VALIDATION_COHORTS))


if __name__ == "__main__":
    main()
