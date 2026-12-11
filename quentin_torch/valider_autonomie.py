"""Evaluate the VRNN on held-out videos, including image-to-image autonomous feedback."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import parametres_transition, proposer, restaurer_reseaux
from .donnees import ECART_TYPE, generer_video
from .haute_resolution import DisqueSousPixels, VideoHauteResolution, adapter_reseaux
from .reseaux import construire_reseaux


def draw_clips(clips, observed, future, resolution, diameter, seed, noise):
    rng = np.random.default_rng(seed)
    seeds = rng.integers(100_000, 900_000, clips)
    starts = rng.integers(64, 450, clips)
    total = observed + future
    if resolution == 32:
        frames = np.stack([generer_video(int(s + total), int(g), bruit=noise)[s:s+total, :, :, 0]
                           for s, g in zip(starts, seeds, strict=True)])
        video = VideoHauteResolution(2, 32, 0, bruit=noise)
        return frames, seeds, starts, video
    videos = [VideoHauteResolution(int(s + total), resolution, int(g), disque=True, diametre=diameter, bruit=noise)
              for s, g in zip(starts, seeds, strict=True)]
    coordinates = np.stack([v.bornes[s:s + total] for v, s in zip(videos, starts, strict=True)])
    return coordinates, seeds, starts, videos[0]


def turns_from_pixels(heights, extremity):
    axis = heights if extremity == "upper" else 1 - heights
    hits = np.zeros(len(axis), dtype=bool)
    previous = -20
    for t in range(4, len(axis) - 4):
        if t - previous < 15 or not axis[t] > .85:
            continue
        pane = axis[t - 4:t + 5]
        if np.isfinite(pane).all() and axis[t] >= pane.max() and min(axis[t] - pane[0], axis[t] - pane[-1]) > .04:
            hits[t] = True
            previous = t
    return hits


def summarize_heights(heights, draws=1):
    visible = np.isfinite(heights)
    context = np.lib.stride_tricks.sliding_window_view(visible, 5, axis=1)
    rev = {edge: np.stack([turns_from_pixels(track, edge) for track in heights]) for edge in ("upper", "lower")}
    crossings = []
    for track in heights:
        detected = np.flatnonzero(np.isfinite(track))
        left, right = detected[:-1], detected[1:]
        low, high = np.minimum(track[left], track[right]), np.maximum(track[left], track[right])
        crossings.append(np.count_nonzero((right - left >= 5) & (right - left <= 48) & (low < .34) & (high > .66)))
    disk_visible = visible.any(1).reshape(-1, draws).any(1)
    both_walls = rev["upper"].any(1) & rev["lower"].any(1)
    result = dict(visible_fraction=float(visible.mean()), clips_with_visible_disk=int(disk_visible.sum()),
                  reappearances_per_clip=float((context[..., -1] & ~context[..., :4].any(axis=-1)).sum(1).mean()),
                  occluder_crossings_per_clip=float(np.mean(crossings)),
                  upper_turns_per_clip=float(rev["upper"].sum(1).mean()),
                  lower_turns_per_clip=float(rev["lower"].sum(1).mean()),
                  clips_with_both_wall_turns=int(both_walls.reshape(-1, draws).any(1).sum()),
                  rollouts_with_both_wall_turns=int(both_walls.sum()))
    return result


def image_measurements(probabilities, truth, visible_area, y_axis, disk_pixels):
    foreground = truth > .75
    bright = (probabilities > .65) & visible_area
    expected = foreground.sum((1, 2))
    count = bright.sum((1, 2))
    intersection = (foreground & bright).sum((1, 2))
    union = (foreground | bright).sum((1, 2))
    y = (bright.sum(2).float() * y_axis).sum(1) / count.clamp_min(1)
    valid = (count >= disk_pixels * .04) & (count <= disk_pixels * 2)
    return torch.stack((torch.where(valid, y, torch.nan), intersection / union.clamp_min(1),
                        (probabilities * foreground).sum((1, 2)) / expected.clamp_min(1),
                        expected.float(), count.float(),
                        (probabilities*visible_area).amax((1, 2))), dim=-1)


def shape_compactness(probabilities, visible_area, y_axis, measures):
    """Compare the area and spatial variance of detected pixels with a disk."""
    bright = (probabilities > .65) & visible_area
    rows = bright.sum(2, dtype=torch.float32)
    columns = bright.sum(1, dtype=torch.float32)
    count = measures[:, 4]
    mass = count.clamp_min(1)
    x = (columns * y_axis).sum(1) / mass
    y = measures[:, 0]
    resolution = probabilities.shape[-1]
    spread = ((rows + columns) * y_axis.square()).sum(1) / mass - x.square() - y.square()
    spread = spread.clamp_min(0) + 1 / (6 * resolution ** 2)
    return count / (2 * np.pi * spread * resolution ** 2)


@torch.inference_mode()
def evaluate(checkpoint, coordinates, video, observed, noise_seed, draws, clip_group, media_indices, temperature=1,
             device="cuda", media_resolution=None, feedback="generated"):
    resolution = video.resolution
    media_resolution = resolution if media_resolution is None else media_resolution
    nets = construire_reseaux(device)
    packed = resolution > 32
    if packed:
        encoder = DisqueSousPixels(video, device)
        adapter_reseaux(nets, resolution, device, compact=True)
        simulation = torch.compile(torch.vmap(encoder._image), fullgraph=True, dynamic=False)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restaurer_reseaux(nets, weights["reseaux"] if "reseaux" in weights else weights)
    for net in nets.values():
        net.eval()
    disk_pixels = np.pi * video.rayon ** 2 if packed else 21
    y_axis = 1 - (torch.arange(resolution, device=device) + .5) / resolution
    visible_area = torch.ones((resolution, resolution), dtype=torch.bool, device=device)
    x0, y0 = video.min_occulteur
    x1, y1 = video.max_occulteur
    visible_area[y0:y1, x0:x1] = False
    def unpack(x):
        return F.pixel_shuffle(x, resolution // 32)[:, 0] if packed else x[:, 0]

    def preview(images):
        if media_resolution != resolution:
            factor = resolution // media_resolution
            images = F.avg_pool2d(images[:, None], factor)[:, 0]
        return images.mul(255).round().byte().cpu().numpy()

    measurements = torch.compile(image_measurements, fullgraph=True, dynamic=False) if device == "cuda" else image_measurements
    sample_generator = torch.Generator(device=device).manual_seed(noise_seed)
    number, total = coordinates.shape[:2]
    all_hidden = torch.randn(number, draws, 32, generator=sample_generator, device=device)
    all_noise = torch.randn(number, draws, total, 128, generator=sample_generator, device=device)
    metrics, ref_tracks, prior_metrics = [], [], []
    demo_array = np.empty((len(media_indices), total, media_resolution, media_resolution), dtype=np.uint8)
    reference_array = np.empty_like(demo_array)
    for offset in range(0, number, clip_group):
        size = min(clip_group, number - offset)
        bounds = torch.as_tensor(coordinates[offset:offset+size], device=device)
        h = all_hidden[offset:offset+size].flatten(0, 1)
        noise = all_noise[offset:offset+size].flatten(0, 1)
        group, references, one_step = [], [], []
        demo_index = torch.as_tensor([ix-offset for ix in media_indices if offset <= ix < offset+size],
                                     device=device, dtype=torch.long)
        stored_indices = [j for j, ix in enumerate(media_indices) if offset <= ix < offset+size]
        for t in range(total):
            real = simulation(bounds[:, t, None]).squeeze(1) if packed else bounds[:, t, None]
            truth = unpack(real).float()
            prior_mean, prior_scale = parametres_transition(nets, h)
            if t < observed:
                enc = nets["encodeur"](real).repeat_interleave(draws, 0)
                mean, scale = proposer(nets, h, enc)
                sampled = prior_mean + prior_scale * noise[:, t]
                prior = nets["decodeur"](torch.cat((nets["transformation_latente"](sampled), h), dim=1))
                prior = unpack(prior).float().sigmoid()
            else:
                mean, scale = prior_mean, temperature * prior_scale
            z = mean + scale * noise[:, t]
            latent = nets["transformation_latente"](z)
            generated = nets["decodeur"](torch.cat((latent, h), dim=1)).float().sigmoid()
            prob = unpack(generated)
            compared = truth.repeat_interleave(draws, 0)
            measured = measurements(prob, compared, visible_area, y_axis, disk_pixels)
            reference = measurements(truth, truth, visible_area, y_axis, disk_pixels)
            score = shape_compactness(prob, visible_area, y_axis, measured)
            expected_shape = shape_compactness(truth, visible_area, y_axis, reference)
            group.append(torch.cat((measured, score[:, None]), dim=1))
            references.append(torch.stack((reference[:, 0], expected_shape), dim=1))
            if t < observed:
                one_step.append(measurements(prior, compared, visible_area, y_axis, disk_pixels))
            elif feedback == "observed":
                enc = nets["encodeur"](real).repeat_interleave(draws, 0)
            else:
                enc = nets["encodeur"](generated.bfloat16() if packed else generated)
            _, state = nets["gru"](torch.cat((latent, enc), dim=1).unsqueeze(1), h.unsqueeze(0).contiguous())
            h = state[0]
            if stored_indices:
                demo_array[stored_indices, t] = preview(prob[demo_index*draws])
                reference_array[stored_indices, t] = preview(truth[demo_index])
        metrics.append(torch.stack(group, dim=1).cpu().numpy())
        ref_tracks.append(torch.stack(references, dim=1).cpu().numpy())
        prior_metrics.append(torch.stack(one_step, dim=1).cpu().numpy())
    return (np.concatenate(metrics), np.concatenate(ref_tracks), np.concatenate(prior_metrics),
            demo_array, reference_array)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--clips", type=int, default=64)
    parser.add_argument("--observed", type=int, default=64)
    parser.add_argument("--future", type=int, default=512)
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--batch", type=int, default=16, help="Simulated scenes evaluated together.")
    parser.add_argument("--tag", default="autonomy")
    parser.add_argument("--checkpoint", type=int)
    parser.add_argument("--test-seed", type=int, default=8801)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--media-resolution", type=int, help="Output size for previews. Metrics use the native grid.")
    parser.add_argument("--feedback", choices=("generated", "observed"), default="generated",
                        help="Score the prior, then use generated pixels or the current observation to update memory.")
    parser.add_argument("--temperature", type=float, default=1., help="Scale the prior sampling noise during autonomous generation.")
    args = parser.parse_args()
    if min(args.clips, args.observed, args.draws, args.batch) < 1 or args.future < 5:
        parser.error("Use positive clip, observation, draw and batch counts and at least five forecast steps.")
    if not np.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Temperature must be finite and nonnegative.")
    torch.set_num_threads(3)
    for run in args.runs:
        start = perf_counter()
        config = json.loads((run / "execution.json").read_text())["parametres"]
        resolution = config.get("resolution", 32)
        media_resolution = min(resolution, 512 if args.media_resolution is None else args.media_resolution)
        if media_resolution < 1 or resolution % media_resolution:
            parser.error("The preview size must divide the native image size.")
        if args.device == "cpu" and resolution != 32:
            parser.error("Use CUDA to evaluate subpixel checkpoints.")
        if resolution > 32 and not config.get("agent", "").startswith("disque_diametre_"):
            parser.error("High-resolution evaluation expects a compact round-disk checkpoint.")
        diameter = float(config.get("agent", "disque_diametre_5pct").removeprefix("disque_diametre_").removesuffix("pct")) / 100
        noise = config.get("bruit", ECART_TYPE)
        coordinates, seeds, starts, video = draw_clips(args.clips, args.observed, args.future, resolution, diameter,
                                                       args.test_seed, noise)
        if resolution == 32:
            mass = (coordinates[:, args.observed] > .75).sum(-1)
            valid = mass.sum(1) > 0
            next_ys = np.where(valid, (mass * np.arange(32)).sum(1) / mass.sum(1).clip(1), np.nan)
        else:
            next_ys = coordinates[:, args.observed, 1]
        if np.isfinite(next_ys).any():
            media = [int(np.nanargmin(next_ys)), int(np.nanargmax(next_ys))]
        else:
            media = [0, args.clips - 1]
        step = args.checkpoint if args.checkpoint is not None else config.get("checkpoint_final", config["images"])
        checkpoint = run / ("checkpoint.pt" if resolution == 32 else f"poids-{step:06d}.pt")
        result, truth, prior, movie, source = evaluate(checkpoint, coordinates, video, args.observed, 6659,
                                                         args.draws, args.batch, media, args.temperature, args.device,
                                                         media_resolution, args.feedback)
        cutoff = args.observed
        min_area = np.pi * video.rayon ** 2 * .30 if resolution > 32 else 7
        mask = result[:, :cutoff, 3] > min_area
        filtered = result[:, :cutoff]
        proposal = dict(visible_test_frames=int(mask.sum()))
        for prefix, measures in (("", filtered), ("prior_", prior)):
            for measure, column in (("mean_visible_disk_probability", 2), ("mean_disk_iou", 1)):
                proposal[prefix + measure] = float(measures[..., column][mask].mean()) if mask.any() else None
        shape = {}
        for label, compactness in (("forecast", result[:, cutoff:, 6]), ("simulation", truth[:, cutoff:, 1])):
            detections = compactness[np.isfinite(compactness)]
            shape[label] = dict(median_compactness=float(np.median(detections)) if len(detections) else None,
                                fraction_below_half=float(np.mean(detections < .5)) if len(detections) else None)
        truth_height = truth[..., 0]
        comparison = dict(clips=args.clips, draws=args.draws, observed=cutoff, autonomous=args.future,
                          image_resolution=resolution, media_resolution=media_resolution, feedback=args.feedback,
                          supervised_state=False, evaluation_device=args.device,
                          temperature=args.temperature, simulation_noise=noise,
                          foreground_weight=config.get("poids_disque", 1), current_frame=proposal,
                          simulation=summarize_heights(truth_height[:, cutoff:]),
                          forecast=summarize_heights(result[:, cutoff:, 0], args.draws),
                          short_simulation=summarize_heights(truth_height[:, cutoff:cutoff+90]),
                          short_forecast=summarize_heights(result[:, cutoff:cutoff+90, 0], args.draws),
                          detected_shape=shape,
                          autonomous_peak_probability=float(result[:, cutoff:, 5].max()),
                          seconds=perf_counter()-start,
                          test_seeds=seeds.tolist(), offsets=starts.tolist(), media_cases=media)
        (run / f"{args.tag}.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(run / f"{args.tag}-tracks.npz", forecast_height=result[..., 0], reference_height=truth_height,
                            forecast_measurements=result, prior_measurements=prior,
                            measurement_names=np.array(["height", "foreground_iou", "foreground_probability",
                                                        "target_area", "detected_area", "peak_probability",
                                                        "compactness"]), reference_compactness=truth[..., 1])
        np.savez_compressed(run / f"{args.tag}-images.npz", forecast=movie, truth=source,
                            forecast_height=result.reshape(args.clips, args.draws, -1, result.shape[-1])[media, 0, :, 0],
                            reference_height=truth_height[media])
        print(run, json.dumps({k:v for k,v in comparison.items() if k not in ("test_seeds","offsets")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
