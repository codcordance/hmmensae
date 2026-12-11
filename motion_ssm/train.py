"""Train and evaluate the disk model on independent synthetic splits."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .infer import rollout
from .model import AUTONOMOUS, OBSERVED, RADIUS, Conditioner, Motion, Raster, Segmenter, image_features, segment_loss, simulate


TRAIN_SEED, PILOT_PROBE_SEED, TEST_SEED = 9013, 8459, 36223
TRAIN_CLIPS = 4096
WINDOWS = 8192
STEPS_PER_CLIP = 160


def features(model, render, states, batch=192):
    with torch.no_grad():
        rows = []
        for group in states.reshape(-1, 3).split(batch):
            images, _ = render(group)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(images.contiguous(memory_format=torch.channels_last))
            rows.append(image_features(logits))
    return torch.cat(rows).reshape(*states.shape[:-1], 4)


@torch.no_grad()
def evaluate_observations(model, render, states):
    stats = []
    for group in states.reshape(-1, states.shape[-1]).split(192):
        images, exact = render(group)
        logits = model(images.contiguous(memory_format=torch.channels_last))
        exact = F.avg_pool2d(exact.float(), 2) > .5
        pred = logits > 0
        intersection = (exact & pred).sum(dim=(1, 2, 3))
        union = (exact | pred).sum(dim=(1, 2, 3))
        ix = exact.any(dim=(1, 2, 3))
        observed = pred.any(dim=(1, 2, 3))
        xy = image_features(logits)[:, :2]
        correction = (xy - group[:, :2]).abs()
        full = exact.sum(dim=(1, 2, 3)) > .88 * np.pi * (RADIUS * logits.shape[-1]) ** 2
        stats.append(torch.cat([
            torch.stack((intersection, union, ix, observed, full), dim=-1), correction
        ], dim=-1))
    t = torch.cat(stats).cpu().numpy()
    visible, has_disk, full = t[:, 2] > 0, t[:, 3] > 0, t[:, 4] > 0
    return dict(positive_frames=int(visible.sum()), no_disk_frames=int((~visible).sum()),
                foreground_iou=float((t[visible, 0] / t[visible, 1]).mean()),
                false_positive_frame_rate=float(has_disk[~visible].mean()),
                false_negative_frame_rate=float((~has_disk[visible]).mean()),
                full_disk_mae_xy=t[full, 5:7].mean(axis=0).tolist())


def train_segmenter(model, raster, train, val, updates, batch, rng, history, dice_weight, focal):
    # The same positions and seed are used at every training resolution.
    render = torch.compile(raster.__call__, fullgraph=True, dynamic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=5e-4)
    flat = train.flatten(0, 1)
    start = perf_counter()
    best_iou = -1.
    best_model = None
    for t in range(1, updates + 1):
        inds = torch.randint(len(flat), (batch,), device="cuda", generator=rng)
        image, mask = render(flat[inds])
        target = F.avg_pool2d(mask.float(), 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(image.contiguous(memory_format=torch.channels_last))
        loss = segment_loss(output, target, dice_weight, focal)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if t % max(1, updates // 16) == 0 or t == updates:
            history.append(dict(stage="vision", update=t, images=t * batch, loss=float(loss.detach())))
        checkpoints = {updates // 4, updates // 2, updates}
        if focal:
            checkpoints.update((updates // 8, 3 * updates // 4))
        if t in checkpoints:
            metrics = evaluate_observations(model, raster, val)
            history.append(dict(stage="vision_validation", update=t, images=t * batch, **metrics))
            if focal and metrics["foreground_iou"] > best_iou:
                best_iou = metrics["foreground_iou"]
                best_model = {key: value.detach().clone() for key, value in model.state_dict().items()}
            print(f"Vision {t:5d}/{updates} · IoU {metrics['foreground_iou']:.4f}", flush=True)
    if best_model is not None:
        model.load_state_dict(best_model)
    torch.cuda.synchronize()
    return perf_counter() - start


def train_conditioner(model, example, target, steps, rng, history):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-4)
    start = perf_counter()
    for t in range(1, steps + 1):
        i = torch.randint(len(example), (256,), device="cuda", generator=rng)
        xy, logit = model(example[i])
        truth = target[i]
        dx, dy = (xy - truth[:, :2]).square().mean(0)
        direction = F.binary_cross_entropy_with_logits(logit, (truth[:, 2] > 0).float())
        loss = 2 * dx + 9 * dy + .25 * direction
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if t % max(1, steps // 16) == 0 or t == steps:
            history.append(dict(stage="conditioner", update=t, loss=float(loss.detach()),
                                direction_accuracy=float(((logit > 0) == (truth[:, 2] > 0)).float().mean())))
    torch.cuda.synchronize()
    return perf_counter() - start


def train_motion(model, states, proposals, targets, updates, rng, history):
    current = states[:, :-1]
    current_xy = torch.stack((current[..., 0], torch.where(current[..., 2] > 0, current[..., 1], 1 - current[..., 1])), -1)
    move = (proposals - current_xy).reshape(-1, 2)
    model.drift.copy_(move.mean(0))
    model.noise_scale.copy_(move.std(0))
    proposal, mapped = proposals.flatten(), targets.flatten()
    contact = torch.nonzero((proposal < .04) | (proposal > .96)).flatten()
    opt = torch.optim.AdamW(model.parameters(), lr=.015, weight_decay=0, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=.00008)
    start = perf_counter()
    for t in range(1, updates + 1):
        ind = torch.randint(len(contact), (4096,), device="cuda", generator=rng)
        use = contact[ind]
        loss = (model(proposal[use]) - mapped[use]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if t % max(1, updates // 16) == 0 or t == updates:
            history.append(dict(stage="transition", update=t, loss=float(loss.detach())))
    torch.cuda.synchronize()
    return perf_counter() - start


@torch.no_grad()
def initial_state(observer, conditioner, render, reference):
    tracks = features(observer, render, reference[:, :OBSERVED])
    xy, logit = conditioner(tracks)
    return torch.cat((xy, torch.where(logit > 0, 1., -1.)[:, None]), dim=1)


@torch.no_grad()
def score_forecast(segmenter, conditioner, motion, raster, truth, seed=1109):
    start = initial_state(segmenter, conditioner, raster, truth)
    result, model_hits = rollout(motion, start, seed)
    future = truth[:, OBSERVED:]
    turns = truth[:, OBSERVED - 1:-1, 2] != future[..., 2]
    within = (result[..., :2] >= -1e-4) & (result[..., :2] <= 1.0001)
    location_error = (start[:, :2] - truth[:, OBSERVED - 1, :2]).abs()
    direction_correct = start[:, 2] == truth[:, OBSERVED - 1, 2]

    def stats(state, hit):
        xy = state[..., :2]
        # Disk has some visible area when any part extends out of the rectangle.
        center_x = RADIUS + (1 - 2 * RADIUS) * xy[..., 0]
        center_y = RADIUS + (1 - 2 * RADIUS) * xy[..., 1]
        visible = ((center_y - RADIUS < .25) | (center_y + RADIUS > .75)
                   | (center_x - RADIUS < 1/32) | (center_x + RADIUS > 31/32))
        appearances = (visible[:, 1:] & ~visible[:, :-1]).sum(1)
        sustained = (visible[:, 4:] & ~visible[:, :-1].unfold(1, 4, 1).any(dim=-1)).sum(1)
        upper = (hit & (state[..., 2] < 0)).sum(1)
        lower = (hit & (state[..., 2] > 0)).sum(1)
        return dict(upper=upper.cpu().numpy(), lower=lower.cpu().numpy(),
                    visible=visible.float().mean(1).cpu().numpy(), reappearances=appearances.cpu().numpy(),
                    reappearances_after_four_hidden=sustained.cpu().numpy())

    model_stats, ref_stats = stats(result, model_hits), stats(future, turns)
    reference_first = turns.int().argmax(1)
    model_first = model_hits.int().argmax(1)
    first_timing = (reference_first - model_first).abs()
    has_both = turns.any(1) & model_hits.any(1)
    fields = dict(clips=len(truth), autonomous_per_clip=AUTONOMOUS, conditioning_per_clip=OBSERVED,
                  bounds_compliant_fraction=float(within.all(dim=2).float().mean()),
                  initial_direction_accuracy=float(direction_correct.float().mean()),
                  initial_xy_mae=location_error.mean(0).cpu().tolist(),
                  first_turn_median_absolute_frame_error=float(first_timing[has_both].float().median()),
                  first_turn_within_4_frames=float((has_both & (first_timing <= 4)).float().mean()),
                  first_turn_correct_wall=float(
                      (has_both & (future[torch.arange(len(truth), device=truth.device), reference_first, 2]
                                   == result[torch.arange(len(truth), device=truth.device), model_first, 2])).float().mean()),
                  clips_with_both_turns=float(((model_stats['upper'] > 0) & (model_stats['lower'] > 0)).mean()))
    rng = np.random.default_rng(117)
    idx = rng.integers(0, len(truth), (1500, len(truth)))
    for name, model_values in model_stats.items():
        ref = ref_stats[name]
        paired = model_values - ref
        fields[name] = dict(model=float(model_values.mean()), reference=float(ref.mean()),
                            paired_95_ci=np.quantile(paired[idx].mean(1), [.025, .975]).tolist())
    return fields, result, model_hits


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment needs a CUDA device.")
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    train, proposals, targets = simulate(TRAIN_CLIPS, STEPS_PER_CLIP, TRAIN_SEED, device)
    probe, _, _ = simulate(384, OBSERVED + AUTONOMOUS, PILOT_PROBE_SEED, device)
    vision_probe = probe[:, 4::45].flatten(0, 1)
    render = Raster(args.resolution, device)
    segmenter = Segmenter().to(device=device, memory_format=torch.channels_last)
    conditioner = Conditioner().to(device)
    motion = Motion().to(device)
    history = []
    start = perf_counter()
    vision_time = train_segmenter(segmenter, render, train, vision_probe, args.vision_steps, args.batch, rng,
                                  history, args.dice_weight, args.focal)
    motion_time = train_motion(motion, train, proposals, targets, args.motion_steps, rng, history)
    sampled = torch.randint(TRAIN_CLIPS, (args.windows,), generator=rng, device=device)
    begin = torch.randint(STEPS_PER_CLIP - OBSERVED + 1, (args.windows, 1), generator=rng, device=device)
    time_axis = begin + torch.arange(OBSERVED, device=device)[None, :]
    examples = train[sampled[:, None], time_axis]
    observations = features(segmenter, render, examples)
    recurrent_time = train_conditioner(conditioner, observations, examples[:, -1], args.conditioner_steps, rng, history)
    torch.cuda.synchronize()
    wall_time = perf_counter() - start
    test_seed = TEST_SEED if args.final else PILOT_PROBE_SEED
    test, _, _ = simulate(args.test_clips, OBSERVED + AUTONOMOUS, test_seed, device)
    segmentation = evaluate_observations(segmenter, render, test[:, 4::45])
    forecast, _, _ = score_forecast(segmenter, conditioner, motion, render, test)
    holdout, held_p, held_t = simulate(512, 128, test_seed + 11, device)
    true_state = holdout[:, 1:, 2] != holdout[:, :-1, 2]
    mapped = (motion(held_p) - held_t).abs()
    contact = (held_p < 0) | (held_p > 1)
    transition = {
        "knot_positions": motion.knots.detach().cpu().tolist(),
        "relu_slopes": motion.slopes.detach().cpu().tolist(),
        "learned_proposal_drift": motion.drift.cpu().tolist(),
        "learned_proposal_noise": motion.noise_scale.cpu().tolist(),
        "contact_mae": float(mapped[contact].mean().detach()),
        "event_accuracy": float(((held_p[..., 1] > motion.knots[1]) == true_state).float().mean()),
    }
    settings = dict(resolution=args.resolution, training_seed=args.seed, simulation_seed=TRAIN_SEED,
                    evaluation_seed=test_seed, unique_simulated_frames=TRAIN_CLIPS * STEPS_PER_CLIP,
                    labeled_windows=args.windows, visual_exposures=args.vision_steps * args.batch,
                    vision_updates=args.vision_steps, conditioner_updates=args.conditioner_steps,
                    transition_updates=args.motion_steps, dice_weight=args.dice_weight, focal=args.focal,
                    radius=RADIUS, observed=OBSERVED, autonomous=AUTONOMOUS)
    metrics = dict(config=settings, seconds=dict(total=wall_time, vision=vision_time, conditioner=recurrent_time,
                   transition=motion_time), segmentation=segmentation, forecast=forecast, transition=transition)
    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    torch.save({name: {k: v.detach().cpu() for k, v in module.state_dict().items()}
                for name, module in (("segmenter", segmenter), ("conditioner", conditioner), ("motion", motion))},
               args.output / "model.pt")
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, choices=(48, 64, 96, 128, 192, 256), default=128)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--vision-steps", type=int, default=768)
    parser.add_argument("--conditioner-steps", type=int, default=850)
    parser.add_argument("--motion-steps", type=int, default=960)
    parser.add_argument("--windows", type=int, default=WINDOWS)
    parser.add_argument("--test-clips", type=int, default=512)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--dice-weight", type=float, default=0.)
    parser.add_argument("--focal", action="store_true")
    parser.add_argument("--final", action="store_true", help="Use the independent final evaluation split.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
