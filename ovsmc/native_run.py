"""Evaluate the optimized spatial decoder at native image resolutions."""

import json
from time import perf_counter

import numpy as np
from scipy.signal import find_peaks
import torch

from .data import DRAW_SEEDS, PAPER_DRAWS, agent_positions, clip_specs, forecast_draws
from .forecast import Forecasts, paired_result, write_results
from .metrics import MOVEMENT, MOTION_AXES, trajectory_scores
from .spatial import NativeVideo, radial_centers, radial_images


CUTOFF = 61


def turn_counts(centers, present):
    """Require evidence of a reversal on both sides of a near-wall extremum."""
    tracks = np.where(present, 1 - (centers[..., 0] + .5) / 32, np.nan)
    counts = np.zeros((len(tracks), 2), dtype=int)
    for sample, height in enumerate(tracks):
        visible = np.flatnonzero(np.isfinite(height))
        runs = np.split(visible, np.flatnonzero(np.diff(visible) != 1) + 1)
        for run in runs:
            if len(run) < 5:
                continue
            for edge, direction in enumerate((height, 1 - height)):
                peaks, _ = find_peaks(direction[run], height=.85, prominence=.04, distance=15, wlen=17)
                counts[sample, edge] += np.count_nonzero((peaks >= 2) & (peaks < len(run) - 2))
    return counts


def summarize_turns(counts):
    return dict(samples=len(counts), upper=int(np.sum(counts[:, 0] > 0)), lower=int(np.sum(counts[:, 1] > 0)),
                both=int(np.sum((counts > 0).all(axis=1))), turns_per_sample=counts.mean(axis=0).tolist())


def paper_demo(forecasts, resolution, output):
    seed, offset, _ = next(clip_specs("paper100"))
    end = 148
    scene = NativeVideo(agent_positions(offset + end, seed)[offset:], resolution)
    geometry = forecasts.sample(scene.descriptors(), *forecast_draws(5, end, archive=PAPER_DRAWS))
    np.savez(output / "paper-geometry.npz", last_observed=CUTOFF - 1, geometry=geometry,
             resolution=resolution, seed=seed, offset=offset)
    indices = np.array((60, 67, 95, 103, 133, 145), dtype=int)
    reference = np.stack([scene.image(index) * np.float32(127.5) for index in indices]).round().astype(np.uint8)
    images = [(255 * radial_images(geometry[0, index], resolution, forecasts.device)).round().byte().cpu().numpy()
              for index in indices]
    np.savez_compressed(output / "native-samples.npz", truth=reference, forecast=np.stack(images), frames=indices)
    print(f"Saved native {resolution} × {resolution} samples", flush=True)
    return summarize_turns(turn_counts(*radial_centers(geometry[:, CUTOFF:], resolution)))


def validate_native(model, diffusion, resolution, output, *, cohorts, observed=CUTOFF, future=87, native_horizontal=False):
    horizontal = resolution if native_horizontal else 32
    forecasts = Forecasts(model, diffusion, geometry=True, horizontal_resolution=horizontal)
    started = perf_counter()
    paper_turns = paper_demo(forecasts, resolution, output)
    if observed != CUTOFF:
        forecasts = Forecasts(model, diffusion, geometry=True, horizontal_resolution=horizontal, observed=observed)
    report = dict(resolution=resolution, score_grid=model.raster_coordinates.shape[-1], observed=observed,
                  autonomous=future, horizontal_render_grid=horizontal, paper=paper_turns, tests={})
    rows = []
    tracks = {}
    stop = observed + future
    timeline = np.arange(observed, stop)
    for name in cohorts:
        scores = []
        predicted_turns, reference_turns = [], []
        predicted_heights, actual_heights = [], []
        for index, (seed, offset, length) in enumerate(clip_specs(name)):
            size = max(length, stop)
            scene = NativeVideo(agent_positions(offset + size, seed)[offset:], resolution)
            draws = forecast_draws(5, size, seed=(DRAW_SEEDS[name] + index if name in DRAW_SEEDS else 0))
            geometry = forecasts.sample(scene.descriptors(), *draws)[:, :stop]
            if future > 87 and name == cohorts[0] and index == 0:
                np.savez(output / "holdout-example.npz", last_observed=observed - 1, geometry=geometry,
                         resolution=resolution, seed=seed, offset=offset)
            actual, actual_visible = scene.centers()
            actual, actual_visible = actual[observed:stop], actual_visible[observed:stop]
            predicted, predicted_visible = radial_centers(geometry[:, observed:], resolution)
            pairs = ((actual[None], actual_visible[None]), (predicted, predicted_visible))
            scores.append([trajectory_scores(centers, present, actual_visible, timeline, include_axes=True)
                           for centers, present in pairs])
            reference_turns.append(turn_counts(*pairs[0]))
            predicted_turns.append(turn_counts(*pairs[1]))
            predicted_heights.append(np.where(predicted_visible, predicted[..., 0], np.nan))
            actual_heights.append(np.where(actual_visible, actual[..., 0], np.nan))
        for measure, margin in (*MOVEMENT, *((axis, None) for axis in MOTION_AXES)):
            reference, prediction = [[row[side][measure] for row in scores] for side in range(2)]
            rows.append(paired_result(name, measure, reference, prediction, margin))
        passed = sum(row["within"] is True for row in rows if row["cohort"] == name)
        reference = summarize_turns(np.concatenate(reference_turns))
        prediction = summarize_turns(np.concatenate(predicted_turns))
        report["tests"][name] = dict(clips=len(scores), passed_motion_checks=passed,
                                     simulation=reference, forecast=prediction)
        tracks[f"{name}_forecast_rows"] = np.stack(predicted_heights)
        tracks[f"{name}_truth_rows"] = np.stack(actual_heights)
        print(f"{name}: {passed}/3 motion checks, {prediction['both']}/{prediction['samples']} both walls", flush=True)
    if rows:
        write_results(output / "validation.csv", rows)
        np.savez_compressed(output / "tracks.npz", **tracks)
    report["evaluation_seconds"] = perf_counter() - started
    (output / "native-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
