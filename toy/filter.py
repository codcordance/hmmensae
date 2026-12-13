"""One online variational SMC update. N is the population, L the proposal batch."""

import math

from torch.distributions import Normal

import torch

from .model import fold, observation_score


def resample(logw_N, count):
    """Systematic resampling with one shared uniform offset."""
    cdf_N = logw_N.softmax(0).cumsum(0)
    cdf_N[-1] = 1
    grid_K = (torch.arange(count) + torch.rand(())) / count
    return torch.searchsorted(cdf_N, grid_K, right=True).clamp_max(len(logw_N) - 1)


def propagate(model, state, y, visible, count, bootstrap=False):
    """K = L or N. Score the unwrapped transition before reducing modulo two."""
    phase_N, logw_N = state
    parent_K = phase_N[resample(logw_N, count)]
    drift, process, sensor = model.parameters_physical()
    prior = Normal(parent_K + drift, process)
    proposal = prior if bootstrap else model.propose(parent_K, y, visible)
    new_K = proposal.rsample()
    score_K = observation_score(fold(new_K), y, visible, sensor)
    logw_K = prior.log_prob(new_K) + score_K - proposal.log_prob(new_K)
    return new_K.remainder(2).detach(), logw_K


def run(model, observations_T, visible_T, particles, batch, train=False, bootstrap=False):
    """Use only the observations and mask. Each new time step starts with detached particles."""
    if train:
        opt_p = torch.optim.Adam([model.theta], lr=0.01)
        opt_q = torch.optim.Adam([*model.mean.parameters(), *model.scale.parameters()], lr=0.001)
    state = torch.rand(particles) * 2, torch.zeros(particles)
    history = []
    for t, (y, visible) in enumerate(zip(observations_T, visible_T, strict=True)):
        if train and not bootstrap:
            _, scores_L = propagate(model, state, y, visible, batch)
            opt_q.zero_grad()
            (-scores_L.logsumexp(0)).backward()
            opt_q.step()

        # Reuse the old population with the updated proposal and fresh noise.
        with torch.set_grad_enabled(train):
            phase_N, logw_N = propagate(model, state, y, visible, particles, bootstrap)
            if train:
                opt_p.param_groups[0]["lr"] = 0.01 / math.sqrt(t + 1)
                opt_p.zero_grad()
                (-logw_N.logsumexp(0)).backward()
                opt_p.step()
        state = phase_N, logw_N.detach()
        with torch.no_grad():
            weights_N = logw_N.softmax(0)
            estimate = weights_N @ fold(phase_N)
            ess = 1 / (particles * weights_N.square().sum())
            history.append(torch.stack((*model.parameters_physical(), estimate, ess)))
    return torch.stack(history)
