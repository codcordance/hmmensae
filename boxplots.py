"""Shared grayscale summary panel for the two OVSMC animations."""

import numpy as np


def render_panel(path, rows, names, targets, title, legend, width):
    """Draw the static boxplots once. Each dot is one complete training run."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    from PIL import Image

    with rc_context({"font.family": "DejaVu Serif", "font.size": 11}):
        fig = Figure(figsize=(12, 2.85), dpi=200)
        axes = fig.subplots(1, 5)
        fig.subplots_adjust(left=0.085, right=0.974, bottom=0.095, top=0.685, wspace=0.75)
        fig.text(0.028, 0.865, title, size=15)
        fig.text(
            0.975,
            0.87,
            legend,
            ha="right",
            color=".22",
            size=11,
        )
        for ax, values, name, target in zip(axes, rows.T, names, targets, strict=True):
            values = values[np.isfinite(values)]
            ax.set_title(name, fontsize=12, pad=10)
            if not len(values):
                ax.text(0.5, 0.5, "Undefined", ha="center", va="center")
                ax.set_axis_off()
                continue
            ax.boxplot(
                values,
                widths=0.34,
                showfliers=False,
                patch_artist=True,
                boxprops={"facecolor": ".91", "edgecolor": "black"},
                medianprops={"color": "black", "linewidth": 1.8},
            )
            ax.scatter(
                np.linspace(1.27, 1.50, len(values)),
                values,
                s=14,
                color=".18",
                zorder=3,
            )
            if target is not None:
                ax.axhline(target, ls=(0, (4, 3)), color=".32", lw=1)
            ax.set_xlim(0.55, 1.62)
            ax.margins(y=0.10)
            ax.set_xticks([])
            ax.tick_params(axis="y", labelsize=10, length=0, pad=5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.grid(axis="y", color=".9", linewidth=0.65)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.savefig(path)
    with Image.open(path) as image:
        return image.convert("L").resize((width, round(width * 285 / 1200)), Image.Resampling.LANCZOS)
