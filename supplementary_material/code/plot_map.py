import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

plt.rcParams.update(
    {"font.family": "DejaVu Serif", "font.size": 12, "axes.unicode_minus": True}
)
import sys

name = sys.argv[1]
method = "t-SNE"
slug = method.lower().replace("-", "")
model_label = "Reference · 100k" if name == "reference_100k" else "Tuned · 900k"
a = np.load("results/" + name + ".npz")
im, p, up = a["img"], a["pos"], a["up"]
vis = (im == 1).any((1, 2))
targets = [
    (0.2, 0.94, 0),
    (0.8, 0.87, 1),
    (0.4, 0.55, 0),
    (0.55, 0.14, 0),
    (0.17, 0.05, 1),
    (0.9, 0.22, 1),
]
ids = [
    np.argmin(
        (p[:, 0] - x) ** 2 + (p[:, 1] / 5 - y) ** 2 + (up != v) + 2 * (vis != (i != 2))
    )
    for i, (x, y, v) in enumerate(targets)
]
keys = ["cnn", "x", "h", "full"]
names = [
    "CNN encoder",
    "Latent sample  $z_t$",
    "GRU memory  $h_{t-1}$",
    "Generative state  $(h_{t-1}, z_t)$",
]
plt.rcParams["mathtext.fontset"] = "dejavuserif"
folder = "results" if "--refit" in sys.argv else "records"
z = np.load(folder + "/" + name + "-tsne.npz")
fig = plt.figure(figsize=(24, 15))


def text(x, y, s, **kw):
    fig.text(x, y, s, va="center", **kw)


def line(x, y, x2, y2):
    fig.add_artist(
        Line2D([x, x2], [y, y2], transform=fig.transFigure, color=".79", lw=0.8)
    )


for y in [0.618, 0.257]:
    line(0.032, y, 0.968, y)
line(0.5, 0.273, 0.5, 0.963)
for i, (k, title) in enumerate(zip(keys, names)):
    l = 0.024 + 0.49 * (i % 2)
    top = 0.979 - 0.361 * (i // 2)
    xy = z[k]
    assert xy.shape == (3200, 2)
    text(l + 0.231, top - 0.026, title, ha="center", fontsize=19)
    for j in range(2):
        ax = fig.add_axes([l + 0.231 * j, top - 0.315, 0.231, 0.244])
        ax.set_axis_off()
        ax.set_title(["Height", "Vertical motion"][j], color=".3", fontsize=13, pad=2)
        sel = vis if k == "cnn" else np.ones(len(up), bool)
        if not j:
            ax.scatter(
                *xy[sel].T,
                c=p[sel, 1] / 5,
                cmap="viridis",
                norm=Normalize(0, 1),
                s=8,
                alpha=0.84,
                edgecolors="none",
            )
        else:
            for v, col in [(0, "#a34415"), (1, "#156888")]:
                ax.scatter(
                    *xy[sel & (up == v)].T,
                    color=col,
                    s=8,
                    alpha=0.59,
                    edgecolors="none",
                )
        if k == "cnn":
            assert np.allclose(xy[~vis], xy[~vis][0])
            ax.scatter(*xy[~vis][0], c=".55", s=62, edgecolors="k", zorder=4)
        ax.margins(0.13)
        ax.set_aspect("equal", adjustable="datalim")
        ax.apply_aspect()
        occupied = []
        for letter, idx in zip("ABCDEF", ids):
            pt = ax.transData.transform(xy[idx]) * 72 / fig.dpi
            opts = [(0, 0)] + [
                (r * np.cos(t), r * np.sin(t))
                for r in (16, 26, 38, 51)
                for t in np.arange(0, 6.28, np.pi / 6)
            ]
            ofs = next(
                d
                for d in opts
                if all(np.linalg.norm(pt + d - b) > 19 for b in occupied)
                and (d != (0, 0) or not (k == "cnn" and letter == "C"))
            )
            occupied.append(pt + ofs)
            ax.annotate(
                letter,
                xy[idx],
                xytext=ofs,
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=9,
                bbox=dict(boxstyle="circle,pad=.28", fc="white", ec="black", lw=0.9),
                arrowprops=dict(arrowstyle="-", lw=0.8, shrinkB=0)
                if ofs != (0, 0)
                else None,
                zorder=6,
            )
    if method == "PCA":
        v1, v2 = z[k + "_share"] * 100
        text(
            l + 0.231,
            top - 0.336,
            f"Variance explained     PC1   {v1:.1f}%      ·      PC2   {v2:.1f}%",
            ha="center",
            fontsize=11,
            color=".3",
        )
text(0.038, 0.224, "Relative height", fontsize=14)
bar = fig.colorbar(
    plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap="viridis"),
    cax=fig.add_axes([0.039, 0.192, 0.175, 0.012]),
    orientation="horizontal",
    ticks=[0, 0.5, 1],
)
bar.outline.set_visible(False)
for x, col, label in [(0.043, "#a34415", "Down"), (0.124, "#156888", "Up")]:
    fig.add_artist(
        Line2D([x], [0.127], marker="o", ms=10, color=col, transform=fig.transFigure)
    )
    text(x + 0.01, 0.127, label, fontsize=14)
for i, idx in enumerate(ids):
    ax = fig.add_axes([0.255 + 0.121 * i, 0.107, 0.09, 0.102])
    ax.axis("off")
    ax.imshow(im[idx], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title("ABCDEF"[i] + "   " + ("↑" if up[idx] else "↓"), fontsize=13, pad=6)
line(0.032, 0.086, 0.968, 0.086)
text(
    0.5,
    0.059,
    model_label
    + "    ·    t-SNE with perplexity 30    ·    3,200 frames from 160 trajectories",
    ha="center",
    fontsize=15,
)
text(
    0.5,
    0.028,
    "A–F mark the same frames across panels. Fully occluded frames share a single CNN representation (C).",
    ha="center",
    fontsize=13,
    color=".3",
)
fig.savefig("results/tsne_" + name.split("_")[0] + ".png", dpi=200)
