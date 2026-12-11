"""Audit autonomous rebounds using only the generated image arrays."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .infer import condition, load_weights, rollout
from .model import AUTONOMOUS, OBSERVED, Raster, simulate
from .pixels import PixelDecoder, Targets, pixel_grid
from .presentation import choose_clips, PANEL


TEST_SEED = 88799
PREDICTION_SEED = 60271


def centroid(images, grid):
    mask = images > .75
    row_mass = mask.sum(dim=-1, dtype=torch.float32)
    count = row_mass.sum(dim=-1)
    minimum = max(1, grid.numel() ** 2 // 4096)
    observed_y = (row_mass * (1 - grid)).sum(dim=-1) / count.clamp_min(1)
    return torch.where(count >= minimum, observed_y, torch.nan)


@torch.compile(fullgraph=True, dynamic=False)
def forecast_heights(decoder, targets, states):
    frame = decoder(states, targets.grid)
    return centroid(frame, targets.grid)


@torch.compile(fullgraph=True, dynamic=False)
def simulator_heights(targets, states):
    frame, _ = targets(states)
    return centroid(frame, targets.grid)


def detect_turns(y, upper):
    """Find near-wall changes of direction from nine consecutive visible centroids."""
    signed = y if upper else 1 - y
    last = -30
    events = np.zeros_like(y, dtype=bool)
    for i in range(4, len(y) - 4):
        middle = signed[i]
        if i - last < 15 or not middle >= .85:
            continue
        window = signed[i - 4:i + 5]
        if np.isfinite(window).all() and middle == window.max() and min(middle - window[0], middle - window[-1]) > .04:
            events[i] = True
            last = i
    return events


def visibility(y):
    return np.isfinite(y)


def measure(y, model, compute_seconds):
    start = perf_counter()
    scene = {}
    for label, data in (("simulation", y), ("model", model)):
        view = visibility(data)
        top = np.stack([detect_turns(trace, True) for trace in data])
        bottom = np.stack([detect_turns(trace, False) for trace in data])
        exposures = np.lib.stride_tricks.sliding_window_view(view, 5, axis=1)
        appearances = (exposures[..., -1] & ~exposures[..., :4].any(axis=-1)).sum(1)
        scene[label] = dict(upper=top.sum(1), lower=bottom.sum(1), visibility=view.mean(1), appearances=appearances)
        if label == "simulation":
            reference_events = (top, bottom)
        else:
            predicted_events = (top, bottom)
    rng = np.random.default_rng(1451)
    bootstrap = rng.integers(0, len(y), size=(1500, len(y)))
    result = dict(clips=len(y), observed=OBSERVED, autonomous=AUTONOMOUS, compute_seconds=compute_seconds,
                  measured_on="decoded images only", detection_threshold=.75,
                  simulator_clips_with_both=float(np.mean((scene["simulation"]["upper"] > 0) &
                                                          (scene["simulation"]["lower"] > 0))),
                  model_clips_with_both=float(np.mean((scene["model"]["upper"] > 0) &
                                                      (scene["model"]["lower"] > 0))))
    for key, actual in scene["model"].items():
        ref = scene["simulation"][key]
        result[key] = dict(simulator=float(ref.mean()), model=float(actual.mean()),
                           paired_95_ci=np.quantile((actual-ref)[bootstrap].mean(1), [.025, .975]).tolist())
    yt = np.stack(reference_events, axis=-1)
    yp = np.stack(predicted_events, axis=-1)
    known, estimated = yt.any((1, 2)), yp.any((1, 2))
    first_ref, first_model = yt.any(-1).argmax(1), yp.any(-1).argmax(1)
    same_wall = np.all(yt[np.arange(len(yt)), first_ref] == yp[np.arange(len(yp)), first_model], axis=-1)
    result["first_turn_correct_wall"] = float((known & estimated & same_wall).mean())
    dt = np.abs(first_ref - first_model)
    result["first_turn_median_error"] = float(np.median(dt[known & estimated & same_wall]))
    result["first_correct_wall_and_within_4"] = float((known & estimated & same_wall & (dt <= 4)).mean())
    result["detector_seconds"] = perf_counter() - start
    return result


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(2)
    device = "cuda"
    args.output.mkdir(parents=True, exist_ok=True)
    observer, conditioner, motion = load_weights(args.dynamics / "model.pt", device)
    decoder = PixelDecoder.load(args.decoder / "decoder.pt", device)
    render = Raster(256, device)
    test, _, _ = simulate(args.clips, OBSERVED + AUTONOMOUS, TEST_SEED, device)
    start = perf_counter()
    starts = []
    for group in test[:, :OBSERVED].split(8):
        actual, _ = render(group.reshape(-1, 3))
        actual = actual.reshape(len(group), OBSERVED, 1, 256, 256)
        starts.append(condition(observer, conditioner, actual))
    pred, _ = rollout(motion, torch.cat(starts), PREDICTION_SEED)
    targets = Targets(args.eval_resolution, device)
    references, models = [], []
    for i, (real, estimated) in enumerate(zip(test[:, OBSERVED:].split(8), pred.split(8), strict=True)):
        ref = []
        model = []
        for state, h in zip(real.flatten(0, 1).split(args.batch), estimated.flatten(0, 1).split(args.batch), strict=True):
            ref.append(simulator_heights(targets, state))
            model.append(forecast_heights(decoder, targets, h))
        references.append(torch.cat(ref).cpu().numpy().reshape(len(real), AUTONOMOUS))
        models.append(torch.cat(model).cpu().numpy().reshape(len(real), AUTONOMOUS))
        if (i + 1) % 16 == 0 or i == len(test.split(8)) - 1:
            print(f"Decoded and measured {min((i + 1)*8, len(test)):,} complete test clips.", flush=True)
    stats = measure(np.concatenate(references), np.concatenate(models), perf_counter() - start)
    stats.update(evaluation_resolution=args.eval_resolution, simulation_seed=TEST_SEED, forecast_seed=PREDICTION_SEED)
    (args.output / "pixel-evaluation.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(args.output / "test-image-heights.npz", simulator=np.concatenate(references),
                        model=np.concatenate(models))
    print(json.dumps(stats, indent=2), flush=True)


@torch.inference_mode()
def collect_media(args):
    torch.set_num_threads(2)
    device = "cuda"
    args.output.mkdir(parents=True, exist_ok=True)
    observer, conditioner, motion = load_weights(args.dynamics / "model.pt", device)
    decoder = PixelDecoder.load(args.decoder / "decoder.pt", device)
    ref, _, _ = simulate(1024, OBSERVED + AUTONOMOUS, TEST_SEED, device)
    clip_indices = choose_clips(ref.cpu().numpy())
    refs = ref[clip_indices]
    render = Raster(256, device)
    images = torch.stack([render(clip[:OBSERVED])[0] for clip in refs])
    x = condition(observer, conditioner, images)
    predictions, _ = rollout(motion, x, PREDICTION_SEED)
    size = 2048
    native = Targets(size, device)

    def collect(states, actual, name):
        frames = np.zeros((OBSERVED + AUTONOMOUS, PANEL, PANEL), dtype=np.uint8)
        height = []
        for i, states_t in enumerate(states.split(4)):
            index = i * 4
            if index < OBSERVED or actual:
                pixels, _ = native(states_t)
            else:
                pixels = decoder(states_t, native.grid)
            height.append(centroid(pixels, native.grid).cpu().numpy())
            for step in (0, 7, 31, 127, 511):
                offset = OBSERVED + step - index
                if 0 <= offset < len(pixels):
                    out = pixels[offset].mul(255).round().byte().cpu().numpy()
                    Image.fromarray(out).save(args.output / f"{name}-step-{step+1:03}.png", optimize=True)
            small = F.interpolate(pixels[:, None], size=(PANEL, PANEL), mode="area")[:, 0]
            frames[index:index + len(states_t)] = small.mul(255).round().byte().cpu().numpy()
        return frames, np.concatenate(height)

    sim, forecast, ys, yf = [], [], [], []
    for i, scenario in enumerate(("upper", "lower")):
        a, b = collect(refs[i], True, f"{scenario}-simulator")
        c, d = collect(torch.cat((refs[i, :OBSERVED], predictions[i])), False, f"{scenario}-model")
        sim.append(a)
        forecast.append(c)
        ys.append(b)
        yf.append(d)
        print(f"Finished native 2048 px playback for {scenario} wall (clip {clip_indices[i]}).", flush=True)
    np.save(args.output / "simulation.npy", np.stack(sim))
    np.save(args.output / "generated.npy", np.stack(forecast))
    np.savez_compressed(args.output / "video-heights.npz", simulator=ys, forecast=yf, clip_indices=clip_indices)
    np.save(args.output / "observations.npy", images.cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("dynamics", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--eval-resolution", type=int, default=256)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--clips", type=int, default=1024)
    parser.add_argument("--media-only", action="store_true")
    args = parser.parse_args()
    if args.media_only:
        collect_media(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
