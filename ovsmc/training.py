"""Train the batched OVSMC approximation with a replayable CUDA step."""

from functools import partial
import math
from time import perf_counter

import torch


STREAMS = 64
PARTICLES = 8
HISTORY = 12
GRAPH_SIZE = 4


class FusedAdam:
    """Adam on the shared model and proposal parameters."""

    def __init__(self, parameters):
        self.parameters = parameters
        self.moments = tuple(torch.zeros_like(parameter) for parameter in parameters)
        self.velocities = tuple(torch.zeros_like(parameter) for parameter in parameters)
        self.iteration = torch.zeros((), dtype=torch.float32, device=parameters[0].device)
        self.iterations = (self.iteration,) * len(parameters)

    @torch.no_grad()
    def step(self, gradients):
        self.iteration.add_(1)
        torch._fused_adam_(self.parameters, gradients, self.moments, self.velocities, [], self.iterations,
                          lr=0.0023, beta1=0.9, beta2=0.999, weight_decay=0.0, eps=1e-8, amsgrad=False, maximize=False)

    def buffers(self):
        return (*self.moments, *self.velocities, self.iteration)


def particle_rows(items):
    return items[:, None].expand(-1, PARTICLES, *items.shape[1:]).flatten(0, 1)


def initial_cloud(model, observation, descriptors, draws):
    hidden = torch.randn((STREAMS * PARTICLES, model.hidden_size), **draws)
    mean, scale = model.proposal(particle_rows(model.encode(descriptors)), hidden)
    latent = mean + scale * torch.randn(mean.shape, **draws)
    weights = model.log_weights(latent, hidden, particle_rows(observation), mean, scale)
    return (hidden.reshape(STREAMS, PARTICLES, 1, -1), latent.reshape(STREAMS, PARTICLES, 1, -1),
            weights.reshape(STREAMS, PARTICLES).softmax(-1))


def importance(model, hidden, latents, descriptors, observation, noise, compiled_proposal):
    lag = latents.shape[2]
    encoding = model.encode(descriptors.flatten(0, 1)).reshape(STREAMS, lag + 1, -1)
    flat_latents = latents.flatten(0, 1)
    sequence = model.advance_hidden(flat_latents, particle_rows(encoding[:, :-1]), hidden.flatten(0, 1)[:, 0])
    current = sequence[:, -1]
    position = flat_latents[:, -1, :2]
    frame = particle_rows(encoding[:, -1])
    if compiled_proposal is None:
        mean, scale = model.proposal(frame, current, position_context=position)
    else:
        mean, scale = compiled_proposal(frame, current.contiguous(), position_context=position.contiguous())
    latent = mean + scale * noise.flatten(0, 1)
    weights = model.log_weights(latent, current, particle_rows(observation), mean, scale, position)
    return sequence.reshape(STREAMS, PARTICLES, lag, -1), latent.reshape(STREAMS, PARTICLES, -1), weights.reshape(STREAMS, PARTICLES)


def train(model, video, seed, *, descriptors=None, epochs=3):
    random = torch.Generator(device=video.device).manual_seed(seed)
    draws = dict(device=video.device, dtype=model.dtype, generator=random)
    parameters = tuple(model.parameters())
    optimizer = FusedAdam(parameters)
    compiled = torch.compile(model.proposal, fullgraph=True, dynamic=False) if model.precision == "fp8" else None
    compute = partial(importance, model, compiled_proposal=compiled)
    streams = torch.arange(STREAMS, device=video.device)[:, None]
    offsets = torch.arange(-HISTORY, 1, device=video.device)

    torch.cuda.synchronize(video.device)
    start = perf_counter()
    if descriptors is None:
        descriptors = torch.cat([model.frame_descriptors(part.to(model.dtype) * 0.5)
                                 for part in video.flatten(0, 1).split(2048)])
        descriptors = descriptors.reshape(STREAMS, video.shape[1], -1)

    def step(particles, features, observation, proposal):
        hidden, latents, weights = particles
        uniforms = torch.rand((STREAMS, PARTICLES), **draws)
        parents = torch.searchsorted(weights.cumsum(-1), uniforms).clamp_max(PARTICLES - 1)
        ancestor_h, ancestor_z = hidden[streams, parents], latents[streams, parents]
        noise = torch.randn((STREAMS, PARTICLES, model.latent_size), **draws)
        sequence, latent, log_weights = proposal(ancestor_h, ancestor_z, features, observation, noise)
        objective = log_weights.logsumexp(-1).mean() - math.log(PARTICLES)
        gradients = torch.autograd.grad(-objective, parameters)
        normalized = log_weights.detach().softmax(-1)
        ess = (PARTICLES * normalized.square().sum(-1)).reciprocal().mean()
        diagnostics = torch.stack((objective.detach(), ess))
        optimizer.step(gradients)
        next_h = torch.cat((ancestor_h[:, :, :1], sequence.detach()), dim=2)[:, :, -HISTORY:]
        next_z = torch.cat((ancestor_z, latent.detach()[:, :, None]), dim=2)[:, :, -HISTORY:]
        return (next_h, next_z, normalized), diagnostics

    last = video.shape[1] - 1
    trace = []
    average = graph = graph_particles = cursor = None
    values = torch.empty((last + 1, 2), device=video.device, dtype=model.dtype)
    for epoch in range(epochs):
        with torch.no_grad():
            particles = initial_cloud(model, video[:, 0].to(model.dtype) * 0.5, descriptors[:, 0], draws)
        current = 1
        while current <= last:
            replay = current > HISTORY and current + GRAPH_SIZE - 1 <= last
            if replay and graph is None:
                graph_particles = tuple(value.clone() for value in particles)
                cursor = torch.tensor([current], device=video.device)
                captured = (*parameters, *optimizer.buffers(), *graph_particles)
                saved = tuple(value.detach().clone() for value in captured)
                rng = random.get_state()
                graph = torch.cuda.CUDAGraph()
                graph.register_generator_state(random)
                with torch.cuda.graph(graph):
                    for _ in range(GRAPH_SIZE):
                        observation = video.index_select(1, cursor)[:, 0].to(model.dtype) * 0.5
                        window = descriptors.index_select(1, cursor + offsets)
                        updated, diagnostics = step(graph_particles, window, observation, compute)
                        for destination, value in zip(graph_particles, updated, strict=True):
                            destination.copy_(value)
                        values.index_copy_(0, cursor, diagnostics[None])
                        cursor.add_(1)
                # Restore the parameters, optimizer and random draws from before capture.
                with torch.no_grad():
                    for destination, value in zip(captured, saved, strict=True):
                        destination.copy_(value)
                    cursor.fill_(current)
                random.set_state(rng)
            if replay:
                graph.replay()
                particles = graph_particles
                current += GRAPH_SIZE
                continue
            observation = video[:, current].to(model.dtype) * 0.5
            window = descriptors[:, max(0, current - HISTORY):current + 1].contiguous()
            particles, values[current] = step(particles, window, observation, compute)
            current += 1
            if graph is not None and current >= HISTORY + 1:
                for destination, value in zip(graph_particles, particles, strict=True):
                    destination.copy_(value)
                cursor.fill_(current)
        torch.cuda.synchronize(video.device)
        if not values[1:].isfinite().all().item():
            raise RuntimeError(f"Nonfinite training diagnostics during epoch {epoch + 1}")
        trace.append(values[1:].mean(0).tolist())
        print(f"{epoch + 1}/{epochs} | {perf_counter() - start:.2f} s | ELBO and ESS {trace[-1]}", flush=True)
        if epoch == epochs - 2:
            average = tuple(value.detach().clone() for value in parameters)
    if average is not None:
        with torch.no_grad():
            torch._foreach_lerp_(average, parameters, 0.5)
            torch._foreach_copy_(parameters, average)
    torch.cuda.synchronize(video.device)
    return trace, perf_counter() - start
