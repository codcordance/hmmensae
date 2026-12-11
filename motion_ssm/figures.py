"""Draw the monochrome figures used in the experiment report."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import font_manager, rcParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .presentation import FONT_DIR


PILOTS = (64, 128, 256)
SEEDS = (17, 29, 47)


def read(path):
    return json.loads(path.read_text())


def fonts():
    for path in FONT_DIR.glob("*.otf"):
        font_manager.fontManager.addfont(path)
    rcParams.update({"font.family": "Latin Modern Roman", "mathtext.fontset": "cm",
                     "font.size": 12, "axes.titleweight": "bold", "axes.edgecolor": "#333333",
                     "text.color": "#151515", "axes.labelcolor": "#151515",
                     "xtick.color": "#3f3f3f", "ytick.color": "#3f3f3f", "legend.frameon": False})


def figure(title, count, cols):
    rows = (count + cols - 1) // cols
    f = Figure(figsize=(13, 3.15 * rows + .55), dpi=165, facecolor="white", layout="constrained")
    FigureCanvasAgg(f)
    f.suptitle(title, x=.018, ha="left", weight="bold", fontsize=23)
    axes = np.array(f.subplots(rows, cols, squeeze=False)).ravel()
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#dddddd", linewidth=.65)
        a.set_axisbelow(True)
        a.tick_params(axis="both", length=3, labelsize=10)
    return f, axes


def title(ax, text, x, y):
    ax.set_title(text, loc="left", pad=9, fontsize=13.5)
    ax.set_xlabel(x, fontsize=11)
    ax.set_ylabel(y, fontsize=11)


def scaling(base, output):
    p = [read(base / f"pilot-{r}" / "metrics.json") for r in PILOTS]
    histories = [read(base / f"pilot-{r}" / "history.json") for r in PILOTS]
    f, a = figure("Resolution and sample budget", 3, 3)
    symbols = (("o", "-", "#111111"), ("s", "--", "#444444"), ("^", ":", "#686868"))
    for r, values, (marker, line, ink) in zip(PILOTS, histories, symbols, strict=True):
        val = [row for row in values if row["stage"] == "vision_validation"]
        a[0].plot([row["images"] for row in val], [row["foreground_iou"] for row in val],
                  marker=marker, linestyle=line, color=ink, label=f"{r} px", linewidth=1.8)
    title(a[0], "Visible disk segmentation", "Training image presentations", "Foreground IoU")
    a[0].set_ylim(0, 1)
    a[0].legend(loc="lower right", fontsize=10)
    directions = [t["forecast"]["first_turn_within_4_frames"] for t in p]
    a[1].plot(PILOTS, directions, "o-", color="#111111", linewidth=1.8)
    title(a[1], "First rebound timing", "Training resolution", "Fraction within four frames")
    a[1].set_xticks(PILOTS)
    a[1].set_ylim(0, 1.01)
    a[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a[2].plot(PILOTS, [t["seconds"]["total"] for t in p], "s-", color="#111111", linewidth=1.8)
    a[2].set_xticks(PILOTS)
    a[2].set_ylim(bottom=0)
    title(a[2], "End-to-end pilot training", "Training resolution", "Seconds on one GPU")
    f.savefig(output / "resolution-sweep.png")


def learning(base, output):
    f, a = figure("Optimization from fresh weights", 3, 3)
    stages = ("vision", "conditioner", "transition")
    stage_title = ("Disk segmentation", "Initial state estimation", "Wall transition")
    patterns = (("-", "#111111"), ("--", "#4c4c4c"), (":", "#696969"))
    for seed, (style, color) in zip(SEEDS, patterns, strict=True):
        run = read(base / f"final-seed-{seed}" / "history.json")
        for k, st in enumerate(stages):
            rows = [j for j in run if j["stage"] == st]
            x = [row["update"] for row in rows]
            y = [max(row["loss"], 1e-14) for row in rows]
            a[k].plot(x, y, linestyle=style, color=color, linewidth=1.6, label=f"Seed {seed}")
            a[k].set_yscale("log")
            a[k].xaxis.set_major_locator(MaxNLocator(4))
            title(a[k], stage_title[k], "Optimizer update", "Training loss")
    a[0].legend(loc="best", fontsize=10)
    f.savefig(output / "learning-curves.png")


def validation(base, output):
    m = read(base / "final-seed-17" / "metrics.json")["forecast"]
    f, a = figure("Autonomous validation", 3, 3)
    intervals = ("upper", "lower", "reappearances_after_four_hidden")
    locations = np.arange(3)
    values = [m[k]["reference"] for k in intervals]
    modeled = [m[k]["model"] for k in intervals]
    a[0].bar(locations - .18, values, .34, color="white", edgecolor="#111111", hatch="///", label="Simulator")
    a[0].bar(locations + .18, modeled, .34, color="#111111", label="Trained forecast")
    a[0].set_xticks(locations, ("Upper", "Lower", "Reappearance"))
    title(a[0], "Turns and reappearances", "Event", "Events per 512 frames")
    a[0].legend(loc="upper left", fontsize=9)
    for j, k in enumerate(intervals):
        ref_diff = m[k]["model"] - m[k]["reference"]
        lo, hi = m[k]["paired_95_ci"]
        a[1].errorbar(ref_diff, j, xerr=[[ref_diff - lo], [hi - ref_diff]], fmt="o", capsize=3, color="#111111")
    a[1].axvline(0, color="#777777", linestyle="--", linewidth=1)
    a[1].set_yticks(locations, ("Upper", "Lower", "Reappearance"))
    title(a[1], "Paired difference with 95% intervals", "Events per clip · forecast minus simulator", "")
    rates = (m["first_turn_correct_wall"], m["first_turn_within_4_frames"],
             m["clips_with_both_turns"], m["bounds_compliant_fraction"])
    a[2].barh(np.arange(4), rates, height=.55, color="#252525")
    a[2].set_yticks(np.arange(4), ("First wall correct", "First turn within 4 frames", "Both walls reached", "Within bounds"))
    a[2].set_xlim(0, 1)
    a[2].xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    title(a[2], "Success rates", "Fraction of applicable observations", "")
    f.savefig(output / "held-out-validation.png")


def hero(base, output):
    m = read(base / "final-seed-17" / "metrics.json")
    f = Figure(figsize=(13, 3.0), dpi=165, facecolor="white")
    FigureCanvasAgg(f)
    d = f.add_axes((0, 0, 1, 1))
    d.set_axis_off()
    d.text(.02, .82, "Learning to bounce", fontsize=45, color="#111111", weight="bold")
    d.text(.022, .57, "A neural state-space model for a moving disk under occlusion", fontsize=21, color="#414141")
    d.axhline(.46, .022, .978, color="#111111", linewidth=.8)
    numbers = (("256 × 256", "training resolution"), ("1,024", "held-out clips"),
               ("64 + 512", "observed and autonomous frames"),
               (f"{m['forecast']['clips_with_both_turns']:.0%}", "clips with turns at both walls"))
    for i, (value, desc) in enumerate(numbers):
        x = .022 + i * .24
        d.text(x, .25, value, fontsize=24, weight="bold")
        d.text(x, .10, desc, fontsize=13, color="#414141")
    f.savefig(output / "report-cover.png")


def observation_masks(output):
    with np.load(output / "observation-audit.npz") as a:
        frames, inputs, masks = (a[k] for k in ("frames", "inputs", "masks"))
    f, axes = figure("The visual encoder", len(frames) * 2, len(frames) * 2)
    for k, frame in enumerate(frames):
        for pane, pixels, lab in ((axes[2*k], inputs[k], "observation"), (axes[2*k+1], masks[k], "disk probability")):
            pane.imshow(pixels, cmap="gray", vmin=0, vmax=1)
            pane.set_title(f"Frame {frame} · {lab}", fontsize=13.5)
            pane.set_axis_off()
    f.savefig(output / "visual-encoder.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fonts()
    scaling(args.base, args.output)
    learning(args.base, args.output)
    validation(args.base, args.output)
    hero(args.base, args.output)
    observation_masks(args.output)


if __name__ == "__main__":
    main()
