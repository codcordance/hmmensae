"""Generate the paper's five samples and score autonomous motion."""

import csv

import numpy as np
import torch

from .data import DRAW_SEEDS, PAPER_DRAWS, forecast_draws, load_clips
from .metrics import MOTION_AXES, MOVEMENT, motion_scores


@torch.no_grad()
def generate(model, video, hidden_noise, latent_noise, diffusion, observed=60, *, geometry=False, horizontal_resolution=32):
    hidden = hidden_noise.contiguous()
    samples, frames = latent_noise.shape[:2]
    horizontal_noise = latent_noise[..., model.latent_size:model.latent_size + 1]
    latent_noise = latent_noise[..., :model.latent_size]
    result = []
    horizontal_scale = horizontal_resolution / 32
    latent = column = None
    for index in range(frames):
        position = None if latent is None else latent[:, :2]
        if index <= observed:
            frame = video[index:index + 1]
            encoded = model.encode(frame if geometry else model.frame_descriptors(frame))
            mean, scale = model.proposal(encoded, hidden, position_context=position)
        else:
            mean, scale = model.prior(hidden, position)
        latent = mean + scale * latent_noise[:, index]
        features = model.latent_features(latent)
        decoded = model.decode(features, hidden)
        if index == 0:
            column = 31 * latent[:, 1:2].sigmoid()
        else:
            proposed = column + diffusion * horizontal_noise[:, index]
            column = 31 - (torch.remainder(proposed, 62) - 31).abs()
        if index <= observed:
            column = torch.lerp(column, 31 * encoded[:, 2:3].sigmoid(), 0.9 * encoded[:, :1])
        if horizontal_resolution == 32:
            rendered_column = column.round()
        else:
            pixel_column = ((column + .5) * horizontal_scale - .5).round()
            rendered_column = (pixel_column + .5) / horizontal_scale - .5
        adjusted = torch.cat((features[:, :1], (rendered_column / 31).clamp(.001, .999).logit(),
                              features[:, 2:]), dim=-1)
        if geometry:
            center, radius = model.spatial_parameters(adjusted, hidden)
            result.append(torch.cat((center, radius[:, None]), dim=-1))
        else:
            result.append(model.decode(adjusted, hidden))

        # Use the fitted horizontal walk for rendering. Feed the learned
        # decoder's probabilities back into the recurrent state.
        encoding = encoded if index <= observed else model.encode(model.frame_descriptors(decoded))
        rnn_input = torch.cat((features, encoding.expand(samples, -1)), dim=-1)
        sequence, _ = model.gru(rnn_input[:, None], hidden[None])
        hidden = sequence[:, 0]
    return torch.stack(result, dim=1)


class Forecasts:
    """Capture one CUDA graph per clip length and replay it with new inputs."""

    def __init__(self, model, diffusion, *, geometry=False, horizontal_resolution=32, observed=61):
        self.model = model
        self.diffusion = diffusion
        self.geometry = geometry
        self.horizontal_resolution = horizontal_resolution
        self.observed = observed
        self.device = next(model.parameters()).device
        self.graphs = {}

    def sample(self, video, hidden, latent):
        source = torch.as_tensor(video, device=self.device, dtype=self.model.dtype)
        inputs = (source if self.geometry else source * 0.5,
                  torch.as_tensor(hidden, device=self.device, dtype=self.model.dtype)[:, :self.model.hidden_size],
                  torch.as_tensor(latent, device=self.device, dtype=self.model.dtype)[..., :self.model.latent_size + 1])
        frames = len(video)
        if frames not in self.graphs:
            buffers = tuple(value.clone() for value in inputs)
            frames_buffer, hidden_buffer, latent_buffer = buffers
            generate(self.model, frames_buffer[:3], hidden_buffer, latent_buffer[:, :3], self.diffusion, observed=1,
                     geometry=self.geometry, horizontal_resolution=self.horizontal_resolution)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                prediction = generate(self.model, *buffers, self.diffusion, observed=self.observed - 1, geometry=self.geometry,
                                      horizontal_resolution=self.horizontal_resolution)
            self.graphs[frames] = (graph, buffers, prediction)
        else:
            graph, buffers, prediction = self.graphs[frames]
            for target, source in zip(buffers, inputs, strict=True):
                target.copy_(source)
        graph.replay()
        return prediction.cpu().numpy()

    def cohort(self, name):
        for index, video in enumerate(load_clips(name)):
            if name == "paper100":
                video = video[:148]
                draws = forecast_draws(5, len(video), archive=PAPER_DRAWS)
            else:
                seed = DRAW_SEEDS[name] + index if name in DRAW_SEEDS else 0
                draws = forecast_draws(5, len(video), seed=seed)
            yield video.astype(np.float32) * 0.5, self.sample(video, *draws)

    def save_paper(self, path):
        (truth, predictions), = self.cohort("paper100")
        np.savez(path, last_observed=np.int32(60), truth_0=truth, forecast_0=predictions)

    def validate(self, cohorts):
        rows = []
        for name in cohorts:
            measurements = []
            for truth, predictions in self.cohort(name):
                cutoff = 61
                last = 148
                target = truth[cutoff:last]
                timeline = np.arange(cutoff, last)
                measurements.append([motion_scores(target, values, timeline, include_axes=True)
                                     for values in (target[None], predictions[:, cutoff:last])])
            for measure, margin in (*MOVEMENT, *((axis, None) for axis in MOTION_AXES)):
                simulator, model = ([row[side][measure] for row in measurements] for side in range(2))
                rows.append(paired_result(name, measure, simulator, model, margin))
            passed = sum(row["within"] is True for row in rows if row["cohort"] == name)
            print(f"{name}: {passed}/3 checks on {len(measurements)} clips", flush=True)
        return rows


def paired_result(cohort, measure, simulator, model, margin):
    from scipy.stats import t

    a, b = np.asarray(simulator), np.asarray(model)
    valid = np.isfinite(a) & np.isfinite(b)
    difference = b[valid] - a[valid]
    count = len(difference)
    center = difference.mean() if count else np.nan
    width = t.ppf(0.975, count - 1) * difference.std(ddof=1) / np.sqrt(count) if count > 1 else np.nan
    return dict(cohort=cohort, measure=measure, videos=count,
                simulator=a[valid].mean() if count else np.nan, forecast=b[valid].mean() if count else np.nan,
                difference=center, lower=center - width, upper=center + width, margin=margin,
                within=bool(abs(center) + width <= margin) if margin is not None else "")


def write_results(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
