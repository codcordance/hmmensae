import csv
import itertools
import sys

import matplotlib
import numpy as np
from scipy.stats import t, ttest_rel

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from PIL import Image

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": ".56",
        "legend.frameon": False,
        "axes.axisbelow": True,
        "hatch.linewidth": 1.2,
    }
)
source = "results" if "--fresh" in sys.argv else "records"
rows = list(csv.DictReader(open(source + "/ablations_paired.csv")))


def holm(rs):
    prev = 0
    for j, r in enumerate(sorted(rs, key=lambda r: float(r["p"]))):
        prev = max(prev, min(1, float(r["p"]) * (len(rs) - j)))
        assert np.isclose(prev, float(r["holm"]))


test = [r for r in rows if r["reference"] == "False"]
assert len(test) == 105
holm(test)


def vals(r):
    return np.array([float(r["seed" + str(i)]) for i in range(8)])


refs = {r["factor"]: vals(r) for r in rows if r["reference"] == "True"}
for r in test:
    a, b = vals(r), refs["native" if r["factor"] in ["H", "D"] else "reference"]
    v = np.isfinite(a + b)
    d = a[v] - b[v]
    assert np.isclose(d.mean(), float(r["delta"])) and np.isclose(
        ttest_rel(a[v], b[v]).pvalue, float(r["p"])
    )
    assert np.allclose(
        d.mean()
        + np.array([-1, 1])
        * d.std(ddof=1)
        * t.ppf(0.975, len(d) - 1)
        / np.sqrt(len(d)),
        [float(r["lower"]), float(r["upper"])],
    )
groups = [list(g) for k, g in itertools.groupby(rows, lambda r: r["panel"])]
fig = plt.figure(figsize=(20, 25))


def text(x, y, s, **kw):
    fig.text(x, y, s, va="center", **kw)


def rule(y):
    fig.add_artist(
        Line2D([0.033, 0.975], [y, y], transform=fig.transFigure, lw=0.8, color=".7")
    )


text(0.033, 0.976, "Search at 100,000 frames", fontsize=21)
text(
    0.975,
    0.976,
    "105 paired comparisons   ·   8 training seeds",
    fontsize=14,
    ha="right",
    color=".28",
)
fig.legend(
    handles=[
        Line2D([], [], marker="D", ms=7, ls="none", color="black", label="Reference"),
        Patch(fc="black", label="Significantly lower error"),
        Patch(fc="white", ec="black", hatch="////", label="Significantly higher error"),
        Patch(fc=".8", label="Not significant"),
    ],
    loc="center",
    bbox_to_anchor=(0.505, 0.95),
    ncol=4,
    fontsize=14,
    columnspacing=3.0,
)
rule(0.929)


def panel(
    left, top, w, height, title, series, limits, ticks, fontsize=12, confirming=False
):
    ax = fig.add_axes((left, top - height, w, height))
    ax.set_title(title, fontsize=15, loc="left", pad=10)
    ax.grid(axis="y", color=".91", lw=0.8)
    ax.axhline(0, color=".32", lw=1.1, zorder=1)
    ax.set_ylim(limits)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda x, pos: (
                "0"
                if abs(x) < 1e-8
                else f"{x:+.2f}".replace("-", "−").rstrip("0").rstrip(".")
            )
        )
    )
    ax.set_xlim(-0.66, len(series) - 0.34)
    labels = [
        r["label"]
        .replace("None³", "None¹")
        .replace("Prior²", "Prior only²")
        .replace("Warm\ncosine", "Warmup\n+ cosine")
        .replace("Exp.", "Exp.")
        for r in series
    ]
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.tick_params(axis="x", length=0, pad=7, labelsize=fontsize)
    ax.tick_params(axis="y", length=0, labelsize=11, pad=6)
    for i, r in enumerate(series):
        if r["reference"] == "True":
            ax.scatter(
                i, 0, s=54, marker="D", c="black", edgecolors="white", lw=0.8, zorder=6
            )
            ax.get_xticklabels()[i].set_fontweight("bold")
            continue
        m, lo, hi, p = [float(r[k]) for k in ("delta", "lower", "upper", "holm")]
        sig = p < 0.05
        if sig:
            ax.get_xticklabels()[i].set_fontweight("bold")
        color = ("black" if m < 0 else "white") if sig else ".8"
        ax.bar(
            i,
            m,
            width=0.64,
            fc=color,
            edgecolor="black" if sig else "none",
            linewidth=0.9,
            hatch="////" if sig and m > 0 else None,
            zorder=2,
        )
        for col, thick in [("white", 3.3), ("black", 1.25)]:
            ax.errorbar(
                i,
                m,
                yerr=[[m - lo], [hi - m]],
                color=col,
                fmt="none",
                elinewidth=thick,
                capsize=3.8,
                capthick=thick,
                zorder=3,
            )
        if confirming or sig:
            sign = -1 if m < 0 else 1
            end = lo if m < 0 else hi
            ax.text(
                i,
                end + sign * (limits[1] - limits[0]) * 0.034,
                f"{m:+.3f}".replace("-", "−"),
                ha="center",
                va="top" if sign < 0 else "bottom",
                fontsize=11,
                fontweight="bold" if sig else "normal",
            )
    return ax


for g, top, ttl in [
    (0, 0.896, "Model particles, N"),
    (2, 0.773, "Proposal draws, L"),
    (1, 0.650, "Recurrent history, W (frames)"),
]:
    panel(
        0.067,
        top,
        0.903,
        0.086,
        ttl,
        groups[g],
        (-0.16, 0.306),
        [-0.1, 0, 0.1, 0.2, 0.3],
    )
panel(
    0.067,
    0.527,
    0.68,
    0.088,
    "Adam learning rate (× 10⁻⁴)",
    groups[3],
    (-0.145, 0.53),
    [-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5],
)
panel(
    0.809,
    0.527,
    0.161,
    0.088,
    "High rates (× 10⁻⁴)",
    groups[4],
    (-0.16, 4.12),
    [0, 1, 2, 3, 4],
)
panel(
    0.067,
    0.400,
    0.258,
    0.088,
    "Latent dimension, D",
    groups[5],
    (-0.15, 0.24),
    [-0.1, 0, 0.1, 0.2],
)
panel(
    0.38,
    0.400,
    0.234,
    0.088,
    "GRU memory, H",
    groups[6],
    (-0.299, 0.37),
    [-0.2, -0.1, 0, 0.1, 0.2, 0.3],
)
panel(
    0.673,
    0.400,
    0.297,
    0.088,
    "Learning rate schedule",
    groups[9],
    (-0.08, 0.30),
    [0, 0.1, 0.2, 0.3],
    11,
)
panel(
    0.067,
    0.272,
    0.426,
    0.081,
    "Resampling",
    groups[7],
    (-0.09, 0.26),
    [-0.05, 0, 0.1, 0.2],
    11.5,
)
panel(
    0.55,
    0.272,
    0.42,
    0.081,
    "Proposal and GRU update",
    groups[8],
    (-0.14, 0.14),
    [-0.1, 0, 0.1],
    11.5,
)
rule(0.158)
data = list(csv.DictReader(open(source + "/default_steps.csv")))
x, m, lo, hi = [
    np.array([float(r[k]) for r in data]) for k in ("frames", "mean", "low95", "high95")
]
a = np.array([[float(r["seed" + str(i)]) for i in range(20)] for r in data])
assert np.allclose(x, np.arange(1, 101) * 10000) and np.allclose(a.mean(1), m)
ref = 9
idx = np.flatnonzero(x != 100000)
pv = ttest_rel(a[idx], a[ref, None], axis=1).pvalue
order = np.argsort(pv)
adj = np.ones(len(x))
adj[idx[order]] = np.minimum(
    1, np.maximum.accumulate(pv[order] * np.arange(len(idx), 0, -1))
)
state = np.where(adj < 0.05, np.sign(m - m[ref]), 0)
print([(k, len(list(g))) for k, g in itertools.groupby(state)])
text(0.033, 0.141, "Motion error over training", fontsize=19)
text(
    0.975,
    0.141,
    "Default configuration   ·   20 training seeds   ·   Pointwise 95% bootstrap interval",
    ha="right",
    fontsize=13,
    color=".28",
)
ax = fig.add_axes((0.067, 0.056, 0.903, 0.071))
ax.grid(axis="y", color=".90")
ax.fill_between(x, lo, hi, color=".84", lw=0)
ax.plot(x, m, "o-", color="black", lw=1.6, ms=3)
ax.axvline(100000, ls=":", color=".3")
ax.scatter(100000, m[ref], marker="D", s=65, edgecolor="white", color="black", zorder=4)
ax.text(115000, 0.81, "100k reference", va="center")
ax.set_ylim(0.17, 0.90)
ax.set_yticks([0.2, 0.4, 0.6, 0.8])
ax.set_ylabel("Mean error")
ax.tick_params(axis="x", bottom=False, labelbottom=False)
strip = fig.add_axes((0.067, 0.045, 0.903, 0.007), sharex=ax)
strip.set_xlim(0, 1005000)
for i, v in enumerate(state):
    strip.axvspan(
        x[i] - 5000,
        x[i] + 5000,
        fc="black" if v < 0 else "white" if v > 0 else ".8",
        ec="black",
        lw=0,
        hatch="////" if v > 0 else None,
    )
strip.scatter(100000, 0.5, marker="D", s=50, edgecolor="white", color="black", zorder=4)
strip.set_ylim(0, 1)
strip.set_yticks([])
strip.set_frame_on(False)
strip.set_xticks(
    np.arange(0, 1000001, 100000),
    ["0"] + [f"{i}k" for i in range(100, 1000, 100)] + ["1M"],
)
strip.tick_params(axis="x", length=0, pad=5)
strip.text(
    -0.01,
    0.5,
    "vs. 100k",
    transform=strip.transAxes,
    ha="right",
    va="center",
    fontsize=11,
)
strip.set_xlabel("Training frames", labelpad=4)
text(
    0.51,
    0.008,
    "The strip compares each checkpoint with 100k. Holm correction at 5% applies separately to the 105 settings and 99 checkpoints.     ¹ Seven valid pairs.     ² Prior during conditioning only.",
    ha="center",
    fontsize=11,
    color=".25",
)
fig.text(
    0.013,
    0.555,
    "Change in mean motion error",
    rotation=90,
    ha="center",
    va="center",
    fontsize=14,
)
p = "results/hyperparameter_tuning.png"
fig.savefig(p, dpi=240)
im = Image.open(p).convert("L")
im.save(p, dpi=(240, 240))
