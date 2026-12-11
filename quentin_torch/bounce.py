"""Fit and test learned vertical disk dynamics independently of the OVSMC experiment."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F


RADIUS = 0.025
RESOLUTION = 1024
TRAIN_FRAMES = 262_144
TRAIN_LENGTH = 512
OBSERVED = 64
FORECAST = 512
SPEED_SCALE = 0.03
HEIGHT_OFFSET = 0.45
HEIGHT_SCALE = 10.0
DEFAULT_OUTPUT = Path("results/quentin/learned-bounce-1024")


def simulate(clips, length, seed, device):
    """The target simulator applies reflection at the two disk-center limits."""
    random = torch.Generator(device=device).manual_seed(seed)
    samples = torch.rand((clips, 3), generator=random, device=device, dtype=torch.float64)
    span = 1 - 2 * RADIUS
    phase = samples[:, 0:1] * (2 * span)
    speed = 0.017 + 0.029 * samples[:, 1:2]
    phase = (phase + speed * torch.arange(length, device=device, dtype=torch.float64)) % (2 * span)
    height = RADIUS + torch.minimum(phase, 2 * span - phase)
    velocity = torch.where(phase < span, speed, -speed)
    horizontal = 0.28 + 0.44 * samples[:, 2:3]
    return height.float(), velocity.float(), horizontal.float()


def raster_centroid(height, horizontal, offsets, resolution):
    """Sum exactly the foreground pixels of a binary disk by horizontal scanline."""
    size = RADIUS * resolution
    yc = height[:, None].double() * resolution - 0.5
    xc = horizontal[:, None].double() * resolution - 0.5
    rows = yc.floor() + offsets
    width_squared = size ** 2 - (rows - yc).square()
    half_width = width_squared.clamp_min(0).sqrt()
    left = (xc - half_width).ceil().clamp_min(0)
    right = (xc + half_width).floor().clamp_max(resolution - 1)
    inside = (width_squared >= 0) & (rows >= 0) & (rows < resolution)
    counts = (right - left + 1).clamp_min(0) * inside
    return (((counts * (rows + 0.5)).sum(1) / counts.sum(1)) / resolution).to(height.dtype)


def measure_centers(height, horizontal, resolution, *, compile_raster):
    offsets = torch.arange(
        -math.ceil(RADIUS * resolution), math.ceil(RADIUS * resolution) + 2,
        device=height.device, dtype=height.dtype,
    )
    raster = torch.compile(raster_centroid, fullgraph=True, dynamic=False) if compile_raster else raster_centroid
    flat, xs = height.flatten(), horizontal.expand_as(height).reshape(-1)
    chunks = [raster(y, x, offsets, resolution)
              for y, x in zip(flat.split(8192), xs.split(8192), strict=True)]
    return torch.cat(chunks).view_as(height)


def design(height, velocity):
    direction = velocity.sign()
    relative = direction * (height - 0.5)
    x = torch.stack(
        ((relative - HEIGHT_OFFSET) * HEIGHT_SCALE,
         velocity.abs() / SPEED_SCALE, torch.ones_like(relative)), dim=-1,
    )
    return x, direction


def samples(height, velocity):
    x, d = design(height[:, :-1], velocity[:, :-1])
    y = (d * (height[:, 1:] - 0.5) - HEIGHT_OFFSET) * HEIGHT_SCALE
    velocity_gain = (velocity[:, 1:] / velocity[:, :-1]).flatten()
    return x.flatten(0, 1), y.flatten(), velocity_gain


def fit_height(x, target, precision):
    if precision == "fp32":
        gram = x.T @ x
        rhs = x.T @ target
    else:
        # FP8 tensor cores require aligned dimensions. Include encoding and padding in the timing.
        rows = math.ceil(len(x) / 16) * 16
        a = F.pad(x.T, (0, rows - len(x), 0, 13)).to(torch.float8_e4m3fn)
        values = torch.cat((x, target[:, None]), dim=1)
        b = F.pad(values.T, (0, rows - len(x), 0, 12)).to(torch.float8_e4m3fn).T
        unit = torch.ones((), device=x.device, dtype=torch.float32)
        statistics = torch._scaled_mm(a, b, unit, unit, out_dtype=torch.float32, use_fast_accum=False)
        gram, rhs = statistics[:3, :3], statistics[:3, 3]
    return torch.linalg.solve(gram, rhs)


def fit(data, precision):
    x, y, observed_gain = data
    impact = observed_gain < 0
    regular = fit_height(x[~impact], y[~impact], precision)
    reflected = fit_height(x[impact], y[impact], precision)
    # The sign of the learned difference identifies when the regular motion bends back.
    selector = regular - reflected
    # Fit the post-step speed gains from the labeled signed velocities.
    speed_sq = x[:, 1].square()
    gains = torch.stack([(speed_sq[m] * observed_gain[m]).sum() / speed_sq[m].sum()
                         for m in (~impact, impact)])
    return regular, reflected, selector, gains


def initial_state(observations):
    diffs = observations.diff(dim=1)
    speed = diffs.abs().median(dim=1).values
    # Select the last clearly observable direction. A short last displacement is
    # ambiguous when the disk was already in contact on the final observed step.
    last, previous = diffs[:, -1], diffs[:, -2]
    direction = torch.where(last.abs() > 0.94 * speed, last.sign(), -previous.sign())
    return observations[:, -1], direction * speed


@torch.no_grad()
def rollout(parameters, observations, steps=FORECAST, *, no_bounce=False):
    height, velocity = initial_state(observations)
    regular, reflected, selector, gains = parameters
    heights, bounces = [], []
    for _ in range(steps):
        x, d = design(height, velocity)
        contact = (x @ selector > 0) & (not no_bounce)
        next_height = torch.where(contact, x @ reflected, x @ regular)
        height = 0.5 + d * (HEIGHT_OFFSET + next_height / HEIGHT_SCALE)
        next_velocity = velocity * torch.where(contact, gains[1], gains[0])
        heights.append(height)
        bounces.append(velocity.sign() != next_velocity.sign())
        velocity = next_velocity
    return torch.stack(heights, dim=1), torch.stack(bounces, dim=1)


def match_events(known, predicted, tolerance):
    """Greedy one-to-one association for ordered events in one clip."""
    correct = 0
    j = 0
    for event in known:
        while j < len(predicted) and predicted[j] < event - tolerance:
            j += 1
        if j < len(predicted) and predicted[j] <= event + tolerance:
            correct += 1
            j += 1
    return correct


def score(true_height, true_velocity, heights, events):
    target = true_height[:, OBSERVED:].cpu().numpy()
    estimate = heights.cpu().numpy()
    flipped = true_velocity[:, OBSERVED:].sign() != true_velocity[:, OBSERVED - 1:-1].sign()
    known, predicted = flipped.cpu().numpy(), events.cpu().numpy()
    result = {"frames": int(target.size),
              "mae_px": float(np.mean(np.abs(estimate - target)) * RESOLUTION)}
    for label, mask in (("overall", np.ones_like(known)), ("top", target > .5), ("bottom", target < .5)):
        target_events = known & mask
        proposed = predicted if label == "overall" else predicted & (
            (estimate > .5) if label == "top" else (estimate <= .5)
        )
        expected, emitted = target_events.sum(), proposed.sum()
        exact = (target_events & proposed).sum()
        matched = sum(match_events(np.flatnonzero(a), np.flatnonzero(b), 1)
                      for a, b in zip(target_events, proposed, strict=True))
        result[label] = dict(
            true_bounces=int(expected), predicted_bounces=int(emitted),
            exact_recall=float(exact / expected),
            recall_within_one_frame=float(matched / expected),
            precision_within_one_frame=float(matched / max(1, emitted)),
        )
    return result


def elapsed(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    result = fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return result, perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    (h, v, x), simulation = elapsed(
        lambda: simulate(TRAIN_FRAMES // TRAIN_LENGTH, TRAIN_LENGTH, 1729, device), device,
    )

    def eager():
        return measure_centers(h, x, RESOLUTION, compile_raster=False)

    centers, eager_cold = elapsed(eager, device)
    eager_warm = median(elapsed(eager, device)[1] for _ in range(3)) if device.type == "cuda" else eager_cold
    timings = dict(simulation_seconds=simulation, raster_eager_cold_seconds=eager_cold,
                   raster_eager_warm_seconds=eager_warm)
    backend = "eager"
    if device.type == "cuda" and not args.no_compile:
        try:
            def compiled():
                return measure_centers(h, x, RESOLUTION, compile_raster=True)

            answer, cold = elapsed(compiled, device)
            timings["raster_compiled_cold_seconds"] = cold
            warm = median(elapsed(compiled, device)[1] for _ in range(3))
            timings["raster_compiled_warm_seconds"] = warm
            difference = float((centers - answer).abs().max() * RESOLUTION)
            timings["raster_max_difference_px"] = difference
            if difference <= 0.0001 and warm < eager_warm:
                centers = answer
                backend = "compile"
        except (RuntimeError, torch._dynamo.exc.BackendCompilerFailed) as error:
            timings["raster_compile_error"] = type(error).__name__
    print(f"{TRAIN_FRAMES:,} frame centroids · {backend} · {json.dumps(timings)}", flush=True)
    data, timings["design_seconds"] = elapsed(lambda: samples(centers, v), device)
    eval_h, eval_v, eval_x = simulate(256, OBSERVED + FORECAST, 13627, device)
    first_frames = measure_centers(eval_h[:, :OBSERVED], eval_x, RESOLUTION, compile_raster=False)
    variants = {}
    for precision in ("fp32", "fp8") if device.type == "cuda" else ("fp32",):
        try:
            params, cold = elapsed(lambda: fit(data, precision), device)
            times = [elapsed(lambda: fit(data, precision), device)[1] for _ in range(7)]
            predicted, events = rollout(params, first_frames)
            if not torch.isfinite(predicted).all():
                raise RuntimeError(f"Non-finite forecast from {precision.upper()} fit")
            variants[precision] = dict(
                fit_cold_seconds=cold, fit_warm_seconds=median(times),
                **score(eval_h, eval_v, predicted, events),
            )
            print(precision.upper(), json.dumps(variants[precision]), flush=True)
            if precision == "fp32":
                best_params, best_pred, best_events = params, predicted, events
        except RuntimeError as error:
            if precision == "fp32":
                raise
            variants[precision] = {"error": str(error).splitlines()[0]}

    name = "fp32"
    if "fit_warm_seconds" in variants.get("fp8", {}):
        low, full = variants["fp8"], variants["fp32"]
        if (low["fit_warm_seconds"] < full["fit_warm_seconds"]
                and low["overall"]["recall_within_one_frame"] >= full["overall"]["recall_within_one_frame"] - .001
                and low["mae_px"] <= full["mae_px"] + .25):
            name = "fp8"
            best_params = fit(data, name)
            best_pred, best_events = rollout(best_params, first_frames)
    baseline_height, baseline_events = rollout(best_params, first_frames, no_bounce=True)
    metrics = dict(training_frames=TRAIN_FRAMES, training_transitions=len(data[0]), resolution=RESOLUTION,
                   observed=OBSERVED, forecast=FORECAST, training_impacts=int((data[2] < 0).sum()),
                   raster_backend=backend,
                   selected_precision=name, timings=timings, variants=variants,
                   no_bounce_baseline=score(eval_h, eval_v, baseline_height, baseline_events))
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    torch.save(tuple(p.cpu() for p in best_params), args.output / "transition.pt")
    np.savez_compressed(
        args.output / "heldout.npz", truth=eval_h.cpu().numpy(), velocity=eval_v.cpu().numpy(),
        x=eval_x.cpu().numpy(), forecast=best_pred.cpu().numpy(), predicted_bounces=best_events.cpu().numpy(),
        conditioning=first_frames.cpu().numpy(), observed=OBSERVED, radius=RADIUS,
    )
    print(f"Selected {name.upper()} · {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
