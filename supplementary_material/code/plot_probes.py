import csv
import sys

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from PIL import Image

mpl.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": ".55",
        "axes.labelsize": 12,
        "font.size": 10,
        "axes.labelpad": 9,
        "xtick.color": ".2",
        "ytick.color": ".2",
        "legend.frameon": False,
        "savefig.dpi": 180,
    }
)


def decorate(ax):
    ax.grid(axis="y", color=".91", lw=0.7)
    ax.set_axisbelow(True)


def smooth(x, y, width):
    valid = np.isfinite(y)
    if sum(valid) < 2:
        return [], []
    u = np.geomspace(x[valid].min(), x[valid].max(), 500)
    w = np.exp(-0.5 * (np.log10(u[:, None] / x[None, valid]) / width) ** 2)
    return u, (w @ y[valid]) / w.sum(1)


from collections import defaultdict

a = defaultdict(list)
x = np.arange(10000, 1000001, 10000)
source = "results" if "--fresh" in sys.argv else "records"
with open(source + "/probes.csv") as table:
    for r in csv.DictReader(table):
        a[int(r["step"]), r["group"], r["target"], r["feature"]].append(
            float(r["score"])
        )
fig, axes = plt.subplots(2, 2, figsize=(14, 7.9))
fig.subplots_adjust(
    left=0.085, right=0.97, bottom=0.132, top=0.9, wspace=0.22, hspace=0.48
)
idx = np.random.default_rng(42).integers(20, size=(2000, 20))
for ax, (g, k, label) in zip(
    axes.flat,
    [
        ("visible", "height", "Visible height · R²"),
        ("hidden", "height", "Hidden height · R²"),
        ("visible", "up", "Visible direction · AUC"),
        ("hidden", "up", "Hidden direction · AUC"),
    ],
):
    decorate(ax)
    ax.set_xscale("log")
    ax.set_xlim(9500, 1100000)
    ax.xaxis.set_major_locator(FixedLocator([10000, 30000, 100000, 300000, 1000000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:,.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("Training frames")
    ax.set_ylabel(label)
    ax.axhline(0.5 if k == "up" else 0, c=".7", lw=0.8)
    for key, title, color, ls, lw in [
        ("encoder", "CNN encoder", "#111111", "--", 1.8),
        ("x", "Latent sample  $z_t$", "#505050", ":", 1.6),
        ("h", "GRU memory  $h_{t-1}$", "#111111", "-", 2.0),
        ("full", "Generative state  $(h_{t-1}, z_t)$", "#777777", "-.", 1.4),
    ]:
        xx = x[(x <= 40000) | (x % 50000 == 0)] if key == "full" else x
        arr = np.array([a[t, g, k, key] for t in xx]).T
        assert arr.shape == (20, len(xx)) and np.isfinite(arr).all()
        m = np.median(arr, axis=0)
        if key == "h":
            ax.fill_between(
                x,
                *np.quantile(np.median(arr[idx], axis=1), [0.025, 0.975], axis=0),
                color=".87",
            )
        ax.plot(*smooth(xx, m, 0.062), ls=ls, c=color, lw=lw, label=title)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="upper center",
    bbox_to_anchor=(0.5, 0.987),
    ncol=4,
    handlelength=3,
)
fig.text(
    0.53,
    0.022,
    "Median across 20 reference runs    ·    Linear probes    ·    64 held-out videos    ·    Shading shows the 95% bootstrap interval for GRU memory",
    ha="center",
    color=".28",
)
path = "results/linear_probes.png"
fig.savefig(path, dpi=300)
im = Image.open(path).convert("L")
im.save(path, dpi=(300, 300))
