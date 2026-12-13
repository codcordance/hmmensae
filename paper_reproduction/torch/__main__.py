"""Train the 32 × 32 VRNN and generate five conditional trajectories."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..data import PAPER_DRAWS, ROOT, forecast_draws, moving_agent
from .filter import entrainer, load_checkpoint, parametres_transition, proposer
from .keras import import_weights
from .resampling import METHODS
from .reseaux import construire_reseaux


@torch.inference_mode()
def generate(nets, prefix_TYX, hidden_SH, noise_STD):
    """S samples, T time steps, H memory, D latent units, Y/X pixels.

    Only the observed prefix enters the encoder directly. After the cutoff the
    transition samples a latent and the GRU receives the decoded probabilities.
    """
    for net in nets.values():
        net.eval()
    codes_TE = nets["encodeur"](prefix_TYX[:, None])
    frames = []
    for t, noise_SD in enumerate(noise_STD.unbind(1)):
        if t < len(prefix_TYX):
            code_SE = codes_TE[t : t + 1].expand(len(hidden_SH), -1)
            mean_SD, scale_SD = proposer(nets, hidden_SH, code_SE)
        else:
            mean_SD, scale_SD = parametres_transition(nets, hidden_SH)
        latent_SD = mean_SD + scale_SD * noise_SD
        features_SD = nets["transformation_latente"](latent_SD)
        pixels_SCYX = nets["decodeur"](torch.cat((features_SD, hidden_SH), -1)).sigmoid()
        frames.append(pixels_SCYX[:, 0])
        if t >= len(prefix_TYX):
            code_SE = nets["encodeur"](pixels_SCYX)
        inputs_SF = torch.cat((features_SD, code_SE), -1)
        _, state = nets["gru"](inputs_SF[:, None], hidden_SH[None].contiguous())
        hidden_SH = state[0]
    return torch.stack(frames, 1)


def progress(step, metrics_T4, seconds):
    print(f"{step:,} frames in {seconds:.2f} s, mean ESS {metrics_T4[-1000:, 2].mean():.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resampling", choices=METHODS, default="systematic")
    parser.add_argument("--frames", type=int, default=100000)
    parser.add_argument("--particle-seed", type=int, default=10002, help="Random stream for OVSMC sampling")
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic kernels for seed comparisons")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--precision",
        choices=("auto", "fp32", "bf16"),
        default="auto",
        help="Use BF16 for the encoder on supported GPUs, FP32 elsewhere",
    )
    parser.add_argument("--output", type=Path, default=Path("results/torch"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, help="Generate from existing Torch weights")
    source.add_argument("--resume", type=Path, help="Continue an interrupted training run")
    args = parser.parse_args()
    if args.deterministic:
        import os

        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    supported = not args.cpu and torch.cuda.is_bf16_supported(including_emulation=False)
    if args.precision == "bf16" and not supported:
        parser.error("Mixed BF16 requires a compatible CUDA GPU")
    out = ROOT / args.output
    out.mkdir(exist_ok=True, parents=True)
    device = "cpu" if args.cpu else "cuda"
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    nets = construire_reseaux(device)
    if args.checkpoint:
        load_checkpoint(nets, ROOT / args.checkpoint)
    else:
        if (out / "model.pt").exists() and not args.resume:
            parser.error("Choose a fresh --output directory or use --resume or --checkpoint")
        with np.load(ROOT / "results/initial-2.npz") as initial:
            import_weights(nets, initial)
        resume = (
            torch.load(ROOT / args.resume, map_location="cpu", weights_only=True) if args.resume else None
        )
        video_TYX, _ = moving_agent(args.frames, 0)
        entrainer(
            nets,
            video_TYX[..., None].astype("float32") / 2,
            graine=args.particle_seed,
            resampling=args.resampling,
            bf16=supported and args.precision != "fp32",
            reprise=resume,
            suivre=progress,
            intervalle=5000,
            intervalle_checkpoint=10000,
            checkpoint=out / "model.pt",
        )
    truth_TYX = moving_agent(61 + 256, 100)[0] * 0.5
    hidden_SH, noise_STD = forecast_draws(5, 148, archive=PAPER_DRAWS)
    prefix_TYX, hidden_SH, noise_STD = [
        torch.as_tensor(x, device=device, dtype=torch.float32) for x in (truth_TYX[:61], hidden_SH, noise_STD)
    ]
    # Keep the five original independent draws for the paper comparison.
    paper_STYX = generate(nets, prefix_TYX, hidden_SH, noise_STD).cpu().numpy()
    if not np.isfinite(paper_STYX).all():
        raise ValueError("Non-finite forecast")
    np.savez(out / "paper.npz", truth_0=truth_TYX[:148], forecast_0=paper_STYX, last_observed=60)

    # For the animation only, share draw 4's initialization and every noise
    # vector through frame 61. The five paths branch at the first prior draw.
    extra_STD = np.random.default_rng(100).standard_normal((5, len(truth_TYX) - 148, 128))
    extra_STD = torch.as_tensor(extra_STD, device=device, dtype=noise_STD.dtype)
    shared_STD = torch.cat((noise_STD, extra_STD), dim=1)
    shared_STD[:, :61] = noise_STD[3, :61]
    shared_SH = hidden_SH[3:4].expand_as(hidden_SH).contiguous()
    samples_STYX = generate(nets, prefix_TYX, shared_SH, shared_STD).cpu().numpy()
    if not np.isfinite(samples_STYX).all():
        raise ValueError("Non-finite rollout")
    np.savez(out / "rollout.npz", truth_0=truth_TYX, forecast_0=samples_STYX, last_observed=60, shared_draw=4)


if __name__ == "__main__":
    main()
