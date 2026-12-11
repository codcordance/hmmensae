"""Train a neural pixel decoder and forecast full grayscale frames."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .model import RADIUS, Raster, simulate


SCENE_SAMPLES = 2048
SCENE_LOGIT_SCALE = 6
TRAIN_SEED = 45021
VALIDATION_SEED = 21219


def pixel_grid(size, device):
    return (torch.arange(size, device=device, dtype=torch.float32) + 0.5) / size


class PixelDecoder(nn.Module):
    """Translate a learned neural field and compose it with a learned static scene."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.full((2,), .93))
        self.offset = nn.Parameter(torch.full((2,), .035))
        self.shape_threshold = nn.Parameter(torch.tensor(.36))
        self.profile = nn.Parameter(torch.full((48,), -3.6))
        self.scene_axes = nn.Parameter(torch.zeros(2, SCENE_SAMPLES))
        self.scene_intensity = nn.Parameter(torch.tensor(-.4))
        self.register_buffer("basis", torch.linspace(0, 1.88, 48))

    def geometry(self, positions, grid):
        """Return neural foreground logits for every pixel of the requested grid."""
        center = positions[:, :2] * self.scale + self.offset
        dx = grid[None, :] - center[:, 0:1]
        dy = (1 - grid[None, :]) - center[:, 1:2]
        relative = torch.stack((dx, dy), dim=1).abs() * 16
        signal = F.relu(relative.unsqueeze(-1) - self.basis)
        field = (signal * F.softplus(self.profile)).sum(dim=-1)
        return 330 * (self.shape_threshold - field[:, 0, None, :] - field[:, 1, :, None])

    def scene(self, grid):
        logits = F.interpolate(self.scene_axes[None], size=grid.numel(), mode="linear", align_corners=False)[0]
        opacity = (SCENE_LOGIT_SCALE * logits).sigmoid()
        return opacity[0, None, :] * opacity[1, :, None]

    def forward(self, positions, grid):
        foreground = self.geometry(positions, grid).sigmoid()
        occlusion = self.scene(grid)
        return foreground * (1 - occlusion) + self.scene_intensity.sigmoid() * occlusion

    @classmethod
    def load(cls, filename, device="cuda"):
        model = cls().to(device)
        state = torch.load(filename, map_location=device, weights_only=True)
        model.load_state_dict(state)
        return model.eval()


class Targets:
    """Raster-derived supervision for the image, foreground, and static opacity fields."""

    def __init__(self, size, device):
        self.grid = pixel_grid(size, device)
        self.render = Raster(size, device)
        axes = Raster(SCENE_SAMPLES, device).occlusion[0]
        self.scene_axes = torch.stack((axes.any(0), axes.any(1))).float()
        self.scene_intensity = 0.5

    def __call__(self, states):
        centers = RADIUS + (1 - 2 * RADIUS) * states[:, :2]
        x = self.grid[None, :] - centers[:, 0:1]
        y = (1 - self.grid[None, :]) - centers[:, 1:2]
        disk = x[:, None, :].square() + y[:, :, None].square() <= RADIUS ** 2
        images = torch.where(self.render.occlusion, 0.5, disk.float())
        return images, disk


def image_loss(model, states, targets):
    image, true_disk = targets(states)
    mask = true_disk.float()
    logits = model.geometry(states, targets.grid)
    disk = logits.sigmoid()
    # Explicitly weight the rare foreground pixels and penalize shape errors.
    ce = .5 * ((F.softplus(-logits) * mask).sum() / mask.sum().clamp_min(1)
               + (F.softplus(logits) * (1 - mask)).sum() / (1 - mask).sum().clamp_min(1))
    dice = 1 - (2 * (disk * mask).sum() + 1) / (disk.sum() + mask.sum() + 1)
    scene = model.scene(targets.grid)
    visible = disk * (1 - scene) + model.scene_intensity.sigmoid() * scene
    error = (visible - image).square()
    foreground = image == 1
    photo = error.mean() + (error * foreground).sum() / foreground.sum().clamp_min(1)
    static = F.binary_cross_entropy_with_logits(SCENE_LOGIT_SCALE * model.scene_axes, targets.scene_axes)
    static = static + (model.scene_intensity.sigmoid() - targets.scene_intensity).square()
    return .25 * ce + dice + .20 * photo + .12 * static, (ce, dice, photo, static)


@torch.no_grad()
def decoder_metrics(model, states, targets, batch=64):
    totals = []
    for item in states.split(batch):
        target, _ = targets(item)
        prediction = model(item, targets.grid)
        truth, expect = target == 1, prediction > .75
        axes = (1, 2)
        a, b = (truth & expect).sum(axes), (truth | expect).sum(axes)
        truth_count, expected_count = truth.sum(axes), expect.sum(axes)
        visible = truth_count >= 16
        vals = torch.stack((a / b.clamp_min(1), visible, expected_count >= 16,
                            (prediction - target).square().mean(axes),
                            (prediction * truth).sum(axes) / truth_count.clamp_min(1), truth_count == 0), dim=-1)
        totals.append(vals)
    m = torch.cat(totals)
    usable = m[:, 1] > 0
    return dict(foreground_iou=float(m[usable, 0].mean()), test_frames=len(m),
                mean_visible_disk_probability=float(m[usable, 4].mean()),
                disk_recall=float(m[usable, 2].mean()),
                false_detections=float(m[m[:, 5] > 0, 2].mean()),
                image_mse=float(m[:, 3].mean()))


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    args.output.mkdir(parents=True, exist_ok=True)
    model = PixelDecoder().to(device)
    targets = Targets(args.resolution, device)
    states, _, _ = simulate(args.frames // 128, 128, TRAIN_SEED, device)
    states = states.flatten(0, 1)
    reference, _, _ = simulate(64, 96, VALIDATION_SEED, device)
    validation = reference[:, ::4].flatten(0, 1)
    validation_batch = min(64, max(1, 16 * (1024 // min(args.resolution, 1024)) ** 2))
    if args.resolution >= 2048:
        validation_batch = 4
    opt = torch.optim.AdamW(model.parameters(), lr=.012, fused=True, weight_decay=0)
    updates = len(states) // args.batch
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=.000025)
    compute = torch.compile(image_loss, fullgraph=True, dynamic=False) if args.compile else image_loss
    order = torch.randperm(len(states), device=device)
    history = []
    start = perf_counter()
    for step, batch in enumerate(order.split(args.batch), 1):
        loss, terms = compute(model, states[batch], targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        log = step % max(1, updates // 32) == 0 or step == updates
        evaluate = step % max(1, updates // 8) == 0 or step == updates
        if log or evaluate:
            data = dict(update=step, images=min(step * args.batch, len(states)), loss=float(loss.detach()),
                        **dict(zip(("foreground_ce", "dice_loss", "pixel_loss", "scene_loss"),
                                   torch.stack(terms).detach().cpu().tolist(), strict=True)))
            if evaluate:
                data.update(decoder_metrics(model, validation, targets, batch=validation_batch))
                print(f"{data['images']:,} frames · IoU {data['foreground_iou']:.4f} · loss {data['loss']:.5g}", flush=True)
            history.append(data)
    torch.cuda.synchronize()
    duration = perf_counter() - start
    native_validation = decoder_metrics(model, validation[::12], Targets(2048, device), batch=3)
    metrics = dict(resolution=args.resolution, native_test_resolution=2048, training_frames=len(states),
                   training_seed=args.seed, updates=updates, seconds=duration,
                   validation_at_training_resolution=decoder_metrics(model, validation, targets, batch=validation_batch),
                   validation_at_2048=native_validation,
                   trainable_parameters=sum(p.numel() for p in model.parameters()))
    (args.output / "decoder-history.json").write_text(json.dumps(history, indent=2) + "\n")
    (args.output / "decoder-metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    torch.save(model.state_dict(), args.output / "decoder.pt")
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=262144)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--no-compile", dest="compile", action="store_false")
    args = parser.parse_args()
    if min(args.frames, args.batch, args.resolution) <= 0 or args.frames % 128 or args.frames % args.batch:
        parser.error("Frame count must be a positive multiple of 128 and of the batch size.")
    train(args)


if __name__ == "__main__":
    main()
