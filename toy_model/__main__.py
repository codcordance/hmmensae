"""Fit the tunnel model once and evaluate the frozen filter on an independent walk."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .filter import run
from .model import TRUTH, Tunnel, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--particles", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", action="store_true", help="Use the prior as proposal")
    parser.add_argument(
        "--gif", action="store_true", help="Render the conditional and autonomous tunnel animation"
    )
    parser.add_argument(
        "--boxplots",
        action="store_true",
        help="Evaluate ten training seeds and include the five boxplots in the GIF if requested",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU workers for boxplots")
    args = parser.parse_args()
    if min(args.steps, args.particles, args.batch, args.workers) < 1:
        parser.error("Counts and workers must be positive")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    model = Tunnel()
    options = {"particles": args.particles, "batch": args.batch, "bootstrap": args.bootstrap}
    train_T, seen_T, _ = simulate(args.steps, args.seed)
    history_TD = run(model, train_T, seen_T, train=True, **options)
    test_T, visible_T, truth_T = simulate(1000, args.seed + 1)
    out = Path(__file__).resolve().parents[1] / "results" / ("bootstrap" if args.bootstrap else "toy_model")
    out.mkdir(exist_ok=True, parents=True)
    panel = None
    if args.boxplots:
        from .evaluate import evaluate, plot_boxplots

        rows, reference = evaluate(
            out, history_TD, args.seed, steps=args.steps, workers=args.workers, **options
        )
        panel = plot_boxplots(out / "boxplots.png", rows, reference)
    if args.gif:
        from .animation import save_gif

        save_gif(out / "tunnel.gif", model, test_T, visible_T, truth_T, args.particles, args.bootstrap, panel)
    test_TD = run(model, test_T, visible_T, **options)
    if not (history_TD.isfinite().all() and test_TD.isfinite().all()):
        raise RuntimeError("Non-finite filter statistics")
    # Reflecting the phase reverses drift without changing observations.
    history_TD[:, 0].abs_()
    error_T = test_TD[:, 3] - truth_T
    print("Absolute drift, process noise, sensor noise:", history_TD[-1, :3].tolist())
    print(
        f"Test RMSE {error_T.square().mean().sqrt():.4f}, "
        f"hidden RMSE {error_T[~visible_T].square().mean().sqrt():.4f}, "
        f"relative ESS {test_TD[:, 4].mean():.3f}"
    )
    torch.save(model.state_dict(), out / "model.pt")
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), layout="constrained")
    for i, label in enumerate(("Absolute drift", "Process noise", "Sensor noise")):
        (line,) = axes[0].plot(history_TD[:, i], label=label)
        axes[0].axhline(TRUTH[i], ls="--", color=line.get_color())
    axes[0].legend(ncol=3)
    axes[0].set_title("Training estimates and true values (dashed)")
    k = min(200, args.steps)
    axes[1].plot(history_TD[:, 4].unfold(0, k, 1).mean(1))
    axes[1].set_title(f"Relative effective sample size ({k}-step average)")
    axes[2].plot(truth_T[:200], "k--", label="True position")
    axes[2].plot(test_TD[:200, 3], label="Filter mean")
    axes[2].plot(test_T[:200].masked_fill(~visible_T[:200], torch.nan), ".", label="Observed")
    axes[2].legend(ncol=3)
    axes[2].set_title("Independent test trajectory")
    fig.savefig(out / "filter.png", dpi=150)


if __name__ == "__main__":
    main()
