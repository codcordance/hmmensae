"""Spatial variational recurrent model used by the two Torch recipes."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .precision import BFloat16Linear, Float8Linear


class MovingAgent(nn.Module):
    latent_size = 32
    dtype = torch.float32

    def __init__(self, precision, grid_size=32):
        super().__init__()
        self.precision = precision
        self.hidden_size = 24 if precision == "bf16" else 32
        width = self.hidden_size
        latent = self.latent_size
        image_linear = Float8Linear if precision == "fp8" else nn.Linear
        latent_linear = BFloat16Linear if precision == "bf16" else nn.Linear
        self.encoder = nn.Sequential(image_linear(6, 64), nn.LeakyReLU(0.2), image_linear(64, 29))
        self.decoder = nn.Sequential(image_linear(latent + width, 64), nn.LeakyReLU(0.2), image_linear(64, 1))

        self.pixel_area = (32 / grid_size) ** 2
        axis = torch.arange(grid_size, dtype=self.dtype)
        rows, columns = torch.meshgrid(axis, axis, indexing="ij")
        factor = grid_size // 32
        coordinates = (torch.stack((rows, columns)) + .5) * (32 / grid_size) - .5
        occluder = ((rows >= 8 * factor) & (rows < 24 * factor)
                    & (columns >= factor) & (columns < 31 * factor))
        visible = (~occluder).flatten().nonzero().squeeze(1)
        self.register_buffer("raster_coordinates", coordinates, persistent=False)
        self.register_buffer("raster_occluder", occluder, persistent=False)
        self.register_buffer("visible_indices", visible, persistent=False)
        self.register_buffer("visible_coordinates", coordinates.flatten(1).index_select(1, visible), persistent=False)
        self.occluder_log_probability = -480 * math.log(2)

        self.latent_encoder = latent_linear(latent, latent - 2)
        self.prior_shared = latent_linear(width, width)
        self.prior_mean = latent_linear(width, latent)
        self.prior_scale = latent_linear(width, latent)
        self.proposal_first = latent_linear(32 + width, width)
        self.proposal_second = latent_linear(width, width)
        self.proposal_mean = latent_linear(width, latent)
        self.proposal_scale = latent_linear(width, latent)
        self.gru = nn.GRU(latent + 32, width, batch_first=True)
        self.proposal_gate = latent_linear(width, width)
        self.eval()
        # cuDNN needs training mode to save the tensors for its backward pass.
        self.gru.train()

    def frame_descriptors(self, frames):
        visible = frames.masked_fill(self.raster_occluder, 0)
        mass = visible.sum(dim=(-2, -1))[:, None]
        coordinates = self.raster_coordinates / 31
        pixels = visible[:, None]
        pixel_count = mass.clamp_min(1) if self.pixel_area == 1 else mass.clamp_min(1 / self.pixel_area)
        center = (pixels * coordinates).sum(dim=(-2, -1)) / pixel_count
        deviation = coordinates - center[:, :, None, None]
        variance = (pixels * deviation.square()).sum(dim=(-2, -1)) / pixel_count
        mass = mass * self.pixel_area
        confidence = (mass / 6).clamp(0, 1)
        return torch.cat((confidence, center.clamp(0.015, 0.985).logit(), mass / 21, variance), dim=-1)

    def encode(self, descriptors):
        with torch.autocast(descriptors.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            features = self.encoder(descriptors).to(self.dtype)
        return torch.cat((descriptors[:, :3], features), dim=-1)

    def latent_features(self, latents):
        features = self.latent_encoder(latents).relu()
        return torch.cat((latents[..., :2], features), dim=-1)

    def spatial_parameters(self, features, hidden):
        inputs = torch.cat((features, hidden), dim=-1)
        with torch.autocast(inputs.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            output = self.decoder(inputs).to(self.dtype)
        position = features[:, :2].sigmoid() * 31
        radius = 1 + 3 * output[:, -1].sigmoid()
        return position, radius

    def decoder_logits(self, features, hidden, *, visible_only=False):
        position, radius = self.spatial_parameters(features, hidden)
        if visible_only:
            distance = ((self.visible_coordinates - position[:, :, None]).square().sum(dim=1) + 0.01).sqrt()
            return 2.5 * (radius[:, None] - distance)
        distance = ((self.raster_coordinates - position[:, :, None, None]).square().sum(dim=1) + 0.01).sqrt()
        return (2.5 * (radius[:, None, None] - distance)).masked_fill(self.raster_occluder, 0)

    def decode(self, features, hidden):
        return self.decoder_logits(features, hidden).sigmoid()

    def prior(self, hidden, position_context=None):
        features = self.prior_shared(hidden).relu()
        mean, scale = self.prior_mean(features), F.softplus(self.prior_scale(features))
        if position_context is None:
            return mean, scale
        position = position_context[:, :2] + mean[:, :2]
        return torch.cat((position, mean[:, 2:]), dim=-1), torch.cat((0.18 * scale[:, :2], scale[:, 2:]), dim=-1)

    def proposal(self, encoded_frame, hidden, position_context=None):
        inputs = torch.cat((encoded_frame.expand(len(hidden), -1), hidden), dim=-1)
        first = self.proposal_first(inputs).relu()
        second = self.proposal_second(first)
        if self.precision == "bf16":
            second = second * self.proposal_gate(first).relu()
        else:
            second = second.relu() * (2 * self.proposal_gate(first).sigmoid())
        mean, scale = self.proposal_mean(second), F.softplus(self.proposal_scale(second))
        confidence, anchor = encoded_frame[:, :1], encoded_frame[:, 1:3]
        if position_context is None:
            coordinate_mean = mean[:, :2] * (1 - 0.85 * confidence) + anchor * confidence
            coordinate_scale = scale[:, :2] * (1 - 0.68 * confidence)
        else:
            predicted = position_context[:, :2] + mean[:, :2]
            coordinate_mean = torch.lerp(predicted, anchor, 0.9 * confidence)
            coordinate_scale = 0.18 * scale[:, :2]
        return torch.cat((coordinate_mean, mean[:, 2:]), dim=-1), torch.cat((coordinate_scale, scale[:, 2:]), dim=-1)

    def advance_hidden(self, latents, encoded, initial):
        features = self.latent_features(latents)
        inputs = torch.cat((features, encoded.expand(len(latents), -1, -1)), dim=-1)
        return self.gru(inputs, initial[None].contiguous())[0]

    def log_weights(self, latent, hidden, observation, mean, scale, position_context=None):
        prior_mean, prior_scale = self.prior(hidden, position_context)
        logits = self.decoder_logits(self.latent_features(latent), hidden, visible_only=True)
        observed = observation if observation.ndim == 2 else observation.flatten(-2).index_select(-1, self.visible_indices)
        emission = (observed * logits - F.softplus(logits)).sum(-1) * self.pixel_area + self.occluder_log_probability
        return gaussian(latent, prior_mean, prior_scale) + emission - gaussian(latent, mean, scale)


def gaussian(value, mean, scale):
    standardized = (value - mean) / scale
    return (-0.5 * standardized.square() - scale.log() - 0.5 * math.log(2 * math.pi)).sum(dim=-1)
