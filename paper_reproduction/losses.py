"""Compare online losses by elapsed time and differences by matched updates."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import ROOT


def read(path, timings=None):
    """Use recorded (update, cumulative seconds) pairs, excluding initialization."""
    if path.suffix == ".npz":
        with np.load(path) as data:
            losses = -data["metrics"][1:, :2]
            clock = data.get("timings")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        losses = state["mesures"][:, :2].numpy()
        clock = state.get("timings")
    if timings is not None:
        clock = np.loadtxt(timings, delimiter=",", ndmin=2)
    if clock is None or not len(clock):
        raise ValueError(f"No timing records in {path}. Supply a two-column timing CSV.")
    clock = np.asarray(clock)
    if not len(losses) or not np.isfinite(losses).all() or not np.isfinite(clock).all():
        raise ValueError(f"Invalid losses or timings in {path}")
    if clock[-1, 0] != len(losses) or (np.diff(clock, axis=0) <= 0).any():
        raise ValueError(f"Timing records must increase and cover every update in {path}")
    return losses, clock


def plot(series, output):
    """Plot block means using common update boundaries and each run's own clock."""
    steps = min(len(values) for _, values, _ in series)
    block = min(2000, max(1, steps // 20))
    ends = np.arange(block, steps, block)
    if len(ends) and steps - ends[-1] < block // 2:
        ends = ends[:-1]
    ends = np.r_[ends, steps]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
            "font.size": 13,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )
    fig, panels = plt.subplots(2, 2, figsize=(12, 6.8), sharex="col", width_ratios=(1.65, 1))
    axes, differences = panels.T
    reference = None
    styles = [("#111111", "-"), ("#00748a", "--"), ("#b15317", "-.")]
    for (name, values, clock), (color, ls) in zip(series, styles):
        means = np.stack([part.mean(0, dtype=np.float64) for part in np.split(values[:steps], ends[:-1])])
        seconds = np.interp(ends, np.r_[0, clock[:, 0]], np.r_[0, clock[:, 1]])
        for i, ax in enumerate(axes):
            ax.plot(seconds, means[:, i], label=name, color=color, ls=ls, lw=2)
            if reference is not None:
                differences[i].plot(ends, means[:, i] - reference[:, i], color=color, ls=ls, lw=1.6)
        if reference is None:
            reference = means
    for ax, title in zip(axes, ("Proposal loss", "Generative model loss")):
        ax.set_title(title, loc="left")
        ax.set_ylabel("Nats per frame")
        ax.grid(axis="y", color=".9")
        ax.set_xscale("log")
    for ax in differences:
        ax.set_title("Difference from Keras", loc="left")
        ax.axhline(0, color=".45", lw=0.9, zorder=0)
        ax.grid(axis="y", color=".9")
        ax.set_xlim(0, steps)
        ax.xaxis.set_major_formatter("{x:,.0f}")
    axes[-1].set_xlabel("Elapsed training time (seconds, log scale)")
    differences[-1].set_xlabel("Training step")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tf", type=Path, default=ROOT / "results/tensorflow.npz")
    parser.add_argument("--torch", type=Path, default=ROOT / "results/torch/model.pt")
    parser.add_argument("--bf16", type=Path)
    for name in ("tf", "torch", "bf16"):
        parser.add_argument(
            f"--{name}-timings", type=Path, help="Optional CSV of update,seconds for older runs"
        )
    parser.add_argument("--output", type=Path, default=ROOT / "results/losses.png")
    args = parser.parse_args()
    precision = torch.load(args.torch, map_location="cpu", weights_only=True)["reglages"][-1]
    label = "PyTorch mixed BF16" if precision == "encoder" else "PyTorch FP32"
    series = [("Keras FP64", *read(args.tf, args.tf_timings)), (label, *read(args.torch, args.torch_timings))]
    if args.bf16:
        series.append(("PyTorch mixed BF16", *read(args.bf16, args.bf16_timings)))
    plot(series, args.output)


if __name__ == "__main__":
    main()
