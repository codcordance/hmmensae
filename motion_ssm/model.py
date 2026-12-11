"""Simulation, observation encoder, and learned transition for the moving disk."""
import math

import torch
from torch import nn
from torch.nn import functional as F


RADIUS = 0.052
OBSERVED = 64
AUTONOMOUS = 512


def simulate(clips, frames, seed, device):
    """Return trajectories, unconstrained proposals, and the next position in proposal coordinates."""
    rng = torch.Generator(device=device).manual_seed(seed)
    xy = torch.rand((clips, 2), generator=rng, device=device)
    direction = torch.randint(0, 2, (clips,), generator=rng, device=device).float().mul_(2).sub_(1)
    noise = torch.randn((frames - 1, clips, 2), generator=rng, device=device)
    scale = torch.tensor((math.sqrt(0.004), math.sqrt(0.004) / 5), device=device)
    proposals, targets = [], []
    states = [torch.cat((xy, direction[:, None]), dim=-1)]
    for perturbation in noise:
        oriented_y = torch.where(direction > 0, xy[:, 1], 1 - xy[:, 1])
        step = torch.stack((xy[:, 0], oriented_y), dim=-1) + perturbation * scale
        step[:, 1] += 0.03
        # This reference simulation supplies labels only.
        within = torch.where(step < 0, -step, torch.where(step > 1, 2 - step, step))
        xy = torch.stack((within[:, 0], torch.where(direction > 0, within[:, 1], 1 - within[:, 1])), dim=-1)
        direction = torch.where(step[:, 1] > 1, -direction, direction)
        proposals.append(step)
        targets.append(within)
        states.append(torch.cat((xy, direction[:, None]), dim=-1))
    return torch.stack(states, dim=1), torch.stack(proposals, dim=1), torch.stack(targets, dim=1)


class Raster:
    def __init__(self, resolution, device):
        self.resolution = resolution
        p = (torch.arange(resolution, device=device, dtype=torch.float32) + 0.5) / resolution
        self.x, self.y = p[None, None, :], p[None, :, None]
        self.occlusion = ((self.x >= 1/32) & (self.x < 31/32)
                          & (self.y >= 0.25) & (self.y < 0.75))

    def __call__(self, positions):
        cx = RADIUS + (1 - 2 * RADIUS) * positions[:, 0, None, None]
        cy = 1 - RADIUS - (1 - 2 * RADIUS) * positions[:, 1, None, None]
        disk = (self.x - cx).square() + (self.y - cy).square() <= RADIUS ** 2
        visible = disk & ~self.occlusion
        image = torch.where(self.occlusion, .5, visible.float())
        return image.unsqueeze(1), visible.unsqueeze(1)


class Segmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 12, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(12, 12, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, kernel_size=1),
        )

    def forward(self, frames):
        return self.layers(frames)


def segment_loss(logits, target, dice_weight, focal=False):
    logits = logits.float()
    if focal:
        target = (target > .5).float()
    positives = target.sum().clamp_min(1)
    probability = logits.sigmoid()
    if focal:
        wrong_probability = torch.where(target > 0, 1 - probability, probability)
        ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        bce = (wrong_probability.square() * ce).mean()
    else:
        negatives = (1 - target).sum().clamp_min(1)
        bce = .5 * ((target * F.softplus(-logits)).sum() / positives
                    + ((1 - target) * F.softplus(logits)).sum() / negatives)
    overlap = (2 * (probability * target).sum() + 1) / (probability.sum() + positives + 1)
    return (1 - dice_weight) * bce + dice_weight * (1 - overlap)


def image_features(logits):
    weights = (logits.float().sigmoid()[:, 0] - .6).clamp_min(0)
    mass = weights.sum(dim=(1, 2))
    grid = weights.shape[-1]
    coords = (torch.arange(grid, device=weights.device, dtype=weights.dtype) + .5) / grid
    x = (weights.sum(1) * coords).sum(1) / mass.clamp_min(1e-5)
    y = (weights.sum(2) * (1 - coords)).sum(1) / mass.clamp_min(1e-5)
    visibility = (mass / (.4 * math.pi * (RADIUS * grid) ** 2)).clamp(max=1.25)
    mask = visibility > .03
    xy = ((torch.stack((x, y), dim=-1) - RADIUS) / (1 - 2 * RADIUS)).clamp(0, 1)
    xy = torch.where(mask[:, None], xy, .5)
    return torch.cat((xy, visibility[:, None], mask[:, None]), dim=-1)


class Conditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(4, 48, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 3))

    def forward(self, features):
        _, hidden = self.gru(features)
        last = self.readout(hidden[0])
        xy = last[:, :2].sigmoid()
        # A nearly complete segmented disk supplies a direct position measurement.
        measured = features[:, -1, 2:3] >= .92
        xy = torch.where(measured, features[:, -1, :2], xy)
        return xy, last[:, 2]


class Motion(nn.Module):
    """Residual ReLU network with trainable thresholds and slopes for wall contacts."""

    def __init__(self):
        super().__init__()
        self.knots = nn.Parameter(torch.tensor([.055, .945]))
        self.slopes = nn.Parameter(torch.tensor([1.25, -1.25]))
        self.register_buffer("drift", torch.zeros(2))
        self.register_buffer("noise_scale", torch.ones(2))

    def forward(self, next_free):
        low, high = self.knots.unbind()
        below, above = self.slopes.unbind()
        return next_free + below * F.relu(low - next_free) + above * F.relu(next_free - high)

    def step(self, state, standard_noise):
        xy, direction = state[:, :2], state[:, 2]
        y = torch.where(direction > 0, xy[:, 1], 1 - xy[:, 1])
        proposed = torch.stack((xy[:, 0], y), dim=-1) + self.drift + self.noise_scale * standard_noise
        x, canonical_y = self(proposed).unbind(dim=-1)
        y = torch.where(direction > 0, canonical_y, 1 - canonical_y)
        bounce = proposed[:, 1] > self.knots[1]
        return torch.stack((x, y, torch.where(bounce, -direction, direction)), dim=-1), bounce
