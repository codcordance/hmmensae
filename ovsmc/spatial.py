"""Native input raster statistics and native output from the spatial decoder."""

from functools import cached_property

import numpy as np
import torch


REFERENCE_SIZE = 32


class NativeVideo:
    """Store the bright pixels as signed rectangles, excluding the gray occluder."""

    def __init__(self, positions, resolution):
        self.resolution = resolution
        self.scale = resolution // REFERENCE_SIZE
        center = np.stack((31 - (31 / 5) * positions[:, 1], 31 * positions[:, 0]), axis=-1)
        radii = np.array(((1.5, 2.5), (2.5, 1.5), (1.5, 1.5)))
        lower = self.pixel_bounds(center[:, None, :] - radii)
        upper = self.pixel_bounds(center[:, None, :] + radii)
        self.mask_lower = np.array((8, 1)) * self.scale
        self.mask_upper = np.array((24, 31)) * self.scale
        self.lower = np.concatenate((lower, np.maximum(lower, self.mask_lower)), axis=1)
        self.upper = np.concatenate((upper, np.minimum(upper, self.mask_upper)), axis=1)
        self.signs = np.array((1, 1, -1, -1, -1, 1), dtype=np.int32)

    def __len__(self):
        return len(self.lower)

    def pixel_bounds(self, coordinates):
        return np.ceil((coordinates + .5) * self.scale - .5).clip(0, self.resolution).astype(np.int32)

    @cached_property
    def moments(self):
        """Compute area, centroid and variance of native bright pixels exactly."""
        lengths = (self.upper - self.lower).clip(min=0)
        area = lengths.prod(axis=-1, dtype=np.int64) * self.signs
        mass = area.sum(axis=1)
        middle = (self.lower + self.upper) / 2 / self.scale - .5
        variance = (lengths.astype(np.float64) ** 2 - 1) / (12 * self.scale ** 2)
        center = (area[..., None] * middle).sum(axis=1) / mass.clip(min=1)[:, None]
        spread = (area[..., None] * (variance + (middle - center[:, None]) ** 2)).sum(axis=1)
        spread /= mass.clip(min=1)[:, None]
        return mass, center, spread.clip(min=0)

    def descriptors(self):
        mass, center, variance = self.moments
        mass = mass / self.scale ** 2
        p = np.clip(center / 31, .015, .985)
        return np.column_stack((np.clip(mass / 6, 0, 1), np.log(p / (1 - p)), mass / 21, variance / 31 ** 2)).astype(np.float32)

    def centers(self):
        mass, center, _ = self.moments
        return center, mass >= 3 * self.scale ** 2

    def likelihood_cells(self, grid, device):
        """Return area-weighted brightness on the likelihood grid outside the occluder."""
        target = grid // REFERENCE_SIZE
        width = self.resolution // grid
        rows = torch.arange(grid, device=device)
        y, x = torch.meshgrid(rows, rows, indexing="ij")
        visible = ~((y >= 8 * target) & (y < 24 * target) & (x >= target) & (x < 31 * target))
        cell_lower = torch.stack((y[visible], x[visible]), dim=-1).to(torch.int32) * width
        cell_upper = cell_lower + width
        lower = torch.as_tensor(self.lower, device=device)
        upper = torch.as_tensor(self.upper, device=device)
        signs = torch.as_tensor(self.signs, device=device)
        cells = torch.empty((len(self), len(cell_lower)), dtype=torch.float16, device=device)
        for start in range(0, len(self), 512):
            end = min(start + 512, len(self))
            begin = torch.maximum(lower[start:end, :, None], cell_lower)
            stop = torch.minimum(upper[start:end, :, None], cell_upper)
            sizes = (stop - begin).clamp_min_(0)
            area = sizes[..., 0] * sizes[..., 1]
            cells[start:end] = (area * signs[None, :, None]).sum(1, dtype=torch.int32) * (2. / width ** 2)
        return cells

    def image(self, index):
        """Materialize one native reference image for a preview or a check."""
        pixels = np.zeros((self.resolution, self.resolution), dtype=np.uint8)
        for (y0, x0), (y1, x1), sign in zip(self.lower[index, :3], self.upper[index, :3], self.signs[:3], strict=True):
            if sign > 0:
                pixels[y0:y1, x0:x1] = 2
        y0, x0 = self.mask_lower
        y1, x1 = self.mask_upper
        pixels[y0:y1, x0:x1] = 1
        return pixels


def radial_centers(geometry, resolution):
    """Centroids of native predictions at probability >= .5, measured by scanlines."""
    scale = resolution // REFERENCE_SIZE
    centers = (geometry[..., :2].astype(np.float64) + .5) * scale - .5
    radius_squared = (geometry[..., 2].astype(np.float64) ** 2 - .01) * scale ** 2
    y, x = centers[..., 0], centers[..., 1]
    radius = int(np.ceil(np.sqrt(radius_squared.max()))) + 1
    rows = np.floor(y).astype(np.int32)[..., None] + np.arange(-radius, radius + 1, dtype=np.int32)
    inside = radius_squared[..., None] - (rows - y[..., None]) ** 2
    half = np.sqrt(inside.clip(min=0))
    begin = np.ceil(x[..., None] - half).clip(0, resolution)
    end = (np.floor(x[..., None] + half) + 1).clip(0, resolution)
    area = (end - begin).clip(min=0)
    in_frame = (inside >= 0) & (rows >= 0) & (rows < resolution)
    hidden = (rows >= 8 * scale) & (rows < 24 * scale)
    begin_hidden = np.maximum(begin, scale)
    end_hidden = np.minimum(end, 31 * scale)
    hidden_area = (end_hidden - begin_hidden).clip(min=0) * hidden
    weights = (area - hidden_area) * in_frame
    sum_x = ((area * (begin + end - 1) - hidden_area * (begin_hidden + end_hidden - 1)) * in_frame).sum(-1) / 2
    mass = weights.sum(-1)
    center = np.stack(((weights * rows).sum(-1), sum_x), axis=-1) / mass.clip(min=1)[..., None]
    return (center + .5) / scale - .5, mass >= 3 * scale ** 2


def radial_images(geometry, resolution, device):
    """Evaluate the model's pixel probabilities directly on the native lattice."""
    geometry = torch.as_tensor(geometry, device=device)
    scale = resolution // REFERENCE_SIZE
    grid = torch.arange(resolution, device=device)
    axis = (grid + .5) / scale - .5
    rows, columns = axis[:, None], axis[None, :]
    y, x, r = geometry.unbind(-1)
    distance = ((rows - y[..., None, None]).square() + (columns - x[..., None, None]).square() + .01).sqrt()
    mask = ((grid[:, None] >= 8 * scale) & (grid[:, None] < 24 * scale)
            & (grid[None, :] >= scale) & (grid[None, :] < 31 * scale))
    return (2.5 * (r[..., None, None] - distance)).masked_fill(mask, 0).sigmoid()
