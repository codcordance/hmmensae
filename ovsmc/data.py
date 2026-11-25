"""Generate the synthetic video from the public Section 5.3 script."""

import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PAPER_DRAWS = DATA / "paper_draws.npz"


def agent_positions(frames: int, seed: int) -> np.ndarray:
    """Simulate the trajectory used to construct the input video."""
    if frames < 1:
        raise ValueError("At least one frame is required")
    random = np.random.RandomState(seed)
    positions = np.empty((frames, 2), dtype=np.float64)
    positions[0] = (random.uniform(high=1.0), 5.0)
    direction = -1
    for index in range(1, frames):
        x = 0.02 * random.randn() + positions[index - 1, 0]
        y = 0.02 * random.randn() + positions[index - 1, 1] + 0.15 * direction
        if x > 1:
            x = 2 - x
        if x < 0:
            x = -x
        if y > 5:
            y = 10 - y
            direction *= -1
        if y < 0:
            y = -y
            direction *= -1
        positions[index] = (x, y)
    return positions


def moving_agent(frames: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return frames with values 0, 1, 2 and their corresponding latent positions."""
    positions = agent_positions(frames, seed)
    video = np.zeros((frames, 32, 32), dtype=np.uint8)
    columns = np.rint(positions[:, 0] * 31).astype(int)
    rows = 31 - np.rint(positions[:, 1] / 5 * 31).astype(int)
    for image, row, column in zip(video, rows, columns, strict=True):
        image[max(0, row - 2):row + 3, max(0, column - 1):column + 2] = 2
        image[max(0, row - 1):row + 2, max(0, column - 2):column + 3] = 2
    video[:, 8:24, 1:-1] = 1
    return video, positions


def forecast_draws(samples: int, frames: int, seed: int = 0, *, archive=None):
    if archive is not None:
        with np.load(archive, allow_pickle=False) as data:
            hidden = data["hidden"]
            latent = data["latent"][:, :frames]
        if hidden.shape != (samples, 32) or latent.shape != (samples, frames, 128):
            raise ValueError("Forecast draw archive does not cover the requested samples and frames")
        return hidden, latent
    random = np.random.default_rng(seed)
    return random.standard_normal((samples, 32)), random.standard_normal((samples, frames, 128))


def fit_horizontal_diffusion(video):
    """Fit a pixel-scale innovation from visible centers at lags of two to six frames."""
    frames = np.asarray(video)
    if frames.ndim == 3:
        frames = frames[None]
    if frames.ndim != 4 or frames.shape[-2:] != (32, 32) or frames.shape[1] < 7:
        raise ValueError("Provide a video or segments of at least seven 32×32 frames")
    columns = (frames == 2).sum(axis=-2, dtype=np.int16)
    mass = columns.sum(axis=-1)
    centers = (columns @ np.arange(32)) / np.maximum(mass, 1)
    visible = (mass >= 20) & (centers >= 3) & (centers <= 28)
    return fit_horizontal_centers(centers, visible)


def fit_horizontal_centers(centers, visible):
    """Fit the same diffusion to observed pixel centroids."""
    lags, mean_squares = [], []
    for lag in range(2, 7):
        present = visible[:, :-lag] & visible[:, lag:]
        increments = (centers[:, lag:] - centers[:, :-lag])[present]
        if len(increments):
            lags.append(lag)
            mean_squares.append(np.square(increments).mean())
    if len(lags) < 2:
        raise ValueError("At least two lags need visible, unclipped positions")
    variance = np.polyfit(lags, mean_squares, 1)[0]
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("The visible positions do not give a positive horizontal diffusion")
    return float(np.sqrt(variance))


# Start each independent cohort at the draw seed used in the experiment.
DRAW_SEEDS = {
    "fresh40": 14821, "phase40": 28943, "phase100": 59701,
    "phase_confirmation100": 69901, "holdout": 83901,
}
VALIDATION_COHORTS = ("eval20", "confirm", "blind40", "fresh40", "phase40",
                      "phase100", "phase_confirmation100", "holdout")


def clip_specs(cohort):
    with (DATA / "clips.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["cohort"] == cohort:
                yield tuple(int(row[key]) for key in ("seed", "offset", "frames"))


def load_clips(cohort):
    for seed, offset, length in clip_specs(cohort):
        frames, _ = moving_agent(offset + length, seed)
        yield frames[offset:]


def prepare_tensorflow_data():
    """Create the two video archives consumed by the TensorFlow runner."""
    for name, seed, frames in (("video_seed_0", 0, 100_000), ("eval_seed_100", 100, 150)):
        path = ROOT / "results" / f"{name}.npz"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            video, positions = moving_agent(frames, seed)
            np.savez_compressed(path, video=video, positions=positions, seed=seed)


if __name__ == "__main__":
    prepare_tensorflow_data()
