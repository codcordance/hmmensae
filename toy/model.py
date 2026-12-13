"""A reflected walk with noisy observations outside a tunnel."""

import math

from torch.distributions import Normal

import torch
from torch import nn

LEFT, RIGHT = 0.35, 0.65
TRUTH = (0.03, 0.02, 0.015)  # drift, process noise, observation noise


def fold(phase):
    """Fold an unbounded phase onto [0, 1], reflecting at both endpoints."""
    return 1 - (phase.remainder(2) - 1).abs()


def simulate(steps, seed):
    rng = torch.Generator().manual_seed(seed)
    drift, process, sensor = TRUTH
    increments_T = drift + process * torch.randn(steps, generator=rng)
    increments_T[0] = 2 * torch.rand((), generator=rng)
    position_T = fold(increments_T.cumsum(0))
    visible_T = (position_T <= LEFT) | (position_T >= RIGHT)
    noisy_T = position_T + sensor * torch.randn(steps, generator=rng)
    return noisy_T * visible_T, visible_T, position_T


class Tunnel(nn.Module):
    """Learn drift and noise scales separately from the Gaussian proposal."""

    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor([0.01, math.log(0.05), math.log(0.05)]))

        def head(bias):
            net = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))
            nn.init.constant_(net[-1].bias, bias)
            return net

        self.mean = head(0)
        self.scale = head(-3)

    def parameters_physical(self):
        drift, log_process, log_sensor = self.theta.unbind()
        return drift, log_process.exp(), log_sensor.exp()

    def propose(self, phase_N, y, visible):
        # Periodic features retain direction even when two phases fold to the same point.
        angle_N = math.pi * phase_N
        inputs_NF = torch.stack(
            (angle_N.cos(), angle_N.sin(), y.expand_as(phase_N), visible.expand_as(phase_N)), -1
        )
        mean_N = phase_N + self.mean(inputs_NF).squeeze(-1)
        scale_N = nn.functional.softplus(self.scale(inputs_NF).squeeze(-1)) + 0.001
        return Normal(mean_N, scale_N)


def observation_score(position_N, y, visible, sensor):
    """Soft visibility penalty keeps weights finite if all particles miss the tunnel."""
    outside_N = (LEFT - position_N).relu() + (position_N - RIGHT).relu()
    inside_N = torch.minimum(position_N - LEFT, RIGHT - position_N).relu()
    distance_N = torch.where(visible, inside_N, outside_N)
    likelihood_N = Normal(position_N, sensor).log_prob(y)
    return visible * likelihood_N - 0.5 * (distance_N / 0.005).square()
