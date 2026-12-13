"""Measure sensitivity to the training filter's random draws on a fixed set of clips."""

import csv
from itertools import pairwise

import numpy as np
import torch

from .data import forecast_draws, moving_agent
from .torch.__main__ import generate
from .torch.filter import load_checkpoint
from .torch.reseaux import construire_reseaux

SEEDS = range(10000, 10010)
CUTOFF, LENGTH = 61, 148
COLUMNS = ("relative_ess", "visibility", "vertical_speed", "crossings", "same_side")


def height(pixels_TYX, visible_TYX):
    """Vertical centroid above the bottom row. Gaps denote fewer than three lit pixels."""
    rows_TY = ((pixels_TYX >= 0.5) & visible_TYX).sum(-1)
    area_T = rows_TY.sum(-1)
    return np.where(area_T >= 3, (rows_TY @ np.arange(31, -1, -1)) / area_T.clip(min=1), np.nan)


def test_clips():
    """The same 300 offsets, 300 independent walks and five draws per walk for every fit."""
    for seed in range(41000, 41300):
        offset = int(np.random.default_rng(seed + 50000).integers(0, 300))
        frames_TYX = moving_agent(LENGTH + offset, seed)[0][offset:] * 0.5
        hidden_SH, noise_STD = forecast_draws(5, LENGTH, seed=seed + 100000)
        yield frames_TYX, hidden_SH, noise_STD


def stable_returns(pixels_STYX):
    """Count returns after >=4 missing frames, flanked by >=3 detections in each band."""
    top_ST = (pixels_STYX[:, :, :8] >= 0.5).sum((-2, -1)) >= 3
    bottom_ST = (pixels_STYX[:, :, 24:] >= 0.5).sum((-2, -1)) >= 3
    # Label simultaneous detections as ambiguous so they cannot count as a gap.
    labels_ST = top_ST.astype(int) + 2 * bottom_ST
    same = crossed = 0
    for labels_T in labels_ST:
        detected = np.flatnonzero(labels_T)
        for i, j in pairwise(detected):
            if j - i <= 4 or i < 2 or j + 2 >= len(labels_T):
                continue
            if 3 in (labels_T[i], labels_T[j]):
                continue
            if not (
                np.all(labels_T[i - 2 : i + 1] == labels_T[i]) and np.all(labels_T[j : j + 3] == labels_T[j])
            ):
                continue
            if labels_T[i] == labels_T[j]:
                same += 1
            else:
                crossed += 1
    return crossed, same


def motion(clips):
    """Average visibility and speed by clip. Pool completed returns for the same-side rate."""
    visible_YX = np.ones((32, 32), dtype=bool)
    visible_YX[8:24, 1:31] = False
    visibility, speed = [], []
    crossed = same = draws = 0
    for pixels_STYX in clips:
        if not np.isfinite(pixels_STYX).all():
            raise ValueError("Non-finite forecast")
        h_ST = np.stack([height(clip_TYX, visible_YX) for clip_TYX in pixels_STYX])
        visibility.append(np.isfinite(h_ST).mean())
        delta = np.abs(np.diff(h_ST, axis=1))
        if np.isfinite(delta).any():
            speed.append(np.nanmean(delta))
        c, s = stable_returns(pixels_STYX)
        crossed += c
        same += s
        draws += len(pixels_STYX)
    return (
        np.mean(visibility),
        np.mean(speed) if speed else np.nan,
        crossed / draws,
        same / (crossed + same) if crossed + same else np.nan,
    )


def forecasts(nets, clips):
    for frames_TYX, hidden_SH, noise_STD in clips:
        inputs = [
            torch.as_tensor(a, dtype=torch.float32) for a in (frames_TYX[:CUTOFF], hidden_SH, noise_STD)
        ]
        yield generate(nets, *inputs).numpy()[:, CUTOFF:]


def score(path, seed, clips):
    nets = construire_reseaux("cpu")
    state = load_checkpoint(nets, path)
    config = state["reglages"]
    if (
        state["prochain_instant"] != 100000
        or state.get("particle_seed") != seed
        or not state.get("deterministic")
        or state.get("resampling") != "systematic"
        or tuple(config[:3]) != (20, 5, 40)
    ):
        raise ValueError(f"Unexpected checkpoint for particle seed {seed}: {path}")
    ess = float(state["mesures"][-2000:, 2].mean()) / config[0]
    return config, (ess, *motion(forecasts(nets, clips)))


def evaluate(directory):
    torch.set_num_threads(3)
    clips = list(test_clips())
    reference = (None, *motion(frames[CUTOFF:][None] for frames, _, _ in clips))
    rows = []
    settings = None
    for seed in SEEDS:
        config, row = score(directory / str(seed) / "model.pt", seed, clips)
        if settings is not None and config != settings:
            raise ValueError("The training video, precision and filter settings must match")
        settings = config
        rows.append(row)
        print(seed, row, flush=True)
    return write_summary(directory, rows, reference)


def write_summary(directory, rows, reference):
    with (directory / "boxplots.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["particle_seed", *COLUMNS])
        writer.writerow(["simulator", *reference])
        writer.writerows((seed, *row) for seed, row in zip(SEEDS, rows, strict=True))
    return np.array(rows), reference


def read_summary(path):
    """Reuse the ten evaluation rows when only the animation layout changes."""
    with path.open(newline="") as f:
        header, simulator, *rows = csv.reader(f)
    if (
        header != ["particle_seed", *COLUMNS]
        or simulator[:2] != ["simulator", ""]
        or [row[0] for row in rows] != list(map(str, SEEDS))
    ):
        raise ValueError(f"Unexpected Monte Carlo summary: {path}")
    return np.array([row[1:] for row in rows], dtype=float), (None, *map(float, simulator[2:]))


def plot_boxplots(path, rows, reference):
    from boxplots import render_panel

    return render_panel(
        path,
        rows,
        ("Relative ESS", "Visibility", "Vertical speed", "Crossings", "Same-side returns"),
        reference,
        f"Monte Carlo variability ({len(rows)} fits)",
        "Only the particle seed varies. Dashed lines show the simulator.",
        1920,
    )
