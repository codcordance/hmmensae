"""Repeat the 1D OVSMC fit and evaluate each parameter estimate on one held-out walk."""

import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
import torch
from torch.distributions import Normal

from .filter import run
from .model import TRUTH, Tunnel, fold, observation_score, simulate


def fit(seed, steps, particles, batch, bootstrap):
    """Report the final parameters and mean relative ESS over the last 2,000 updates."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    model = Tunnel()
    y_T, visible_T, _ = simulate(steps, seed)
    history_TD = run(
        model, y_T, visible_T, particles, batch, train=True, bootstrap=bootstrap
    )
    if not torch.isfinite(history_TD).all():
        raise ValueError(f"Non-finite training statistics for seed {seed}")
    return summarize(history_TD)


def summarize(history_TD):
    drift, process, sensor = history_TD[-1, :3].tolist()
    return abs(drift), process, sensor, history_TD[-2000:, 4].mean().item()


@torch.no_grad()
def grid_score(y_T, visible_T, drift, process, sensor, size=800):
    """Mean log score on a periodic phase grid with the filter's soft visibility penalty."""
    grid_G = torch.arange(size, dtype=torch.float64) * (2 / size)
    # Integrate the wrapped transition with five periodic copies and grid spacing 2/G.
    delta_GG = grid_G[None, :] - grid_G[:, None] - drift
    normal = Normal(grid_G.new_zeros(()), grid_G.new_tensor(process))
    transition_GG = sum(
        normal.log_prob(delta_GG - 2 * k).exp() for k in range(-2, 3)
    ) * (2 / size)
    folded_G = fold(grid_G)
    mass_G = torch.full_like(grid_G, 1 / size)
    total = grid_G.new_zeros(())
    for y, visible in zip(y_T, visible_T, strict=True):
        prior_G = mass_G @ transition_GG
        logw_G = prior_G.log() + observation_score(
            folded_G, y, visible, grid_G.new_tensor(sensor)
        )
        normalizer = logw_G.logsumexp(0)
        mass_G = (logw_G - normalizer).exp()
        total += normalizer
    return (total / len(y_T)).item()


def evaluate(
    out,
    history_TD,
    seed,
    steps=30000,
    particles=1000,
    batch=5,
    bootstrap=False,
    seeds=10,
    workers=4,
):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    test_seed = 999 if 999 not in range(seed, seed + seeds) else seed + seeds
    y_T, visible_T, _ = simulate(3000, test_seed)
    reference = grid_score(y_T, visible_T, *TRUTH)
    first = summarize(history_TD)
    rows = [(*first, grid_score(y_T, visible_T, *first[:3]))]
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=min(workers, seeds)) as pool:
        fits = pool.map(
            fit,
            range(seed + 1, seed + seeds),
            repeat(steps),
            repeat(particles),
            repeat(batch),
            repeat(bootstrap),
        )
        for index, params in enumerate(fits, start=seed + 1):
            score = grid_score(y_T, visible_T, *params[:3])
            if not np.isfinite(score):
                raise ValueError(f"Non-finite grid score for seed {index}")
            rows.append((*params, score))
            print(
                f"Seed {index}  drift, process noise, sensor noise, ESS and grid score: {rows[-1]}",
                flush=True,
            )
    if not np.isfinite(rows).all() or not np.isfinite(reference):
        raise ValueError("Non-finite grid score or training statistics")
    with (out / "boxplots.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "seed",
                "absolute_drift",
                "process_noise",
                "sensor_noise",
                "relative_ess",
                "test_log_score",
                "true_parameter_score",
            ]
        )
        for i, row in enumerate(rows, start=seed):
            writer.writerow([i, *row, reference])
    return np.array(rows), reference


def plot_boxplots(path, rows, reference):
    """Render a static panel so the distribution stays fixed during the rollout."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    from PIL import Image

    names = (
        "Absolute drift",
        "Process noise",
        "Sensor noise",
        "Relative ESS",
        "Test log score",
    )
    targets = (*TRUTH, None, reference)
    with rc_context({"font.family": "DejaVu Serif", "font.size": 11}):
        fig = Figure(figsize=(12, 2.85), dpi=200)
        axes = fig.subplots(1, 5)
        fig.subplots_adjust(
            left=0.085, right=0.974, bottom=0.095, top=0.685, wspace=0.75
        )
        fig.text(0.028, 0.865, f"Estimates across {len(rows)} training runs", size=15)
        fig.text(
            0.975,
            0.87,
            "Each dot represents one run. Dashed lines use the true parameters.",
            ha="right",
            color=".22",
            size=11,
        )
        for ax, values, name, target in zip(axes, rows.T, names, targets, strict=True):
            ax.set_title(name, fontsize=12, pad=10)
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
        return image.convert("L").resize((1200, 285), Image.Resampling.LANCZOS)
