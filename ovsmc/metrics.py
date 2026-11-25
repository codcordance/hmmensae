"""Score generated frames and render the protocol used in Figures 6 and 7."""

import numpy as np


MOVEMENT = (
    ("predicted_visible_presence", 0.10),
    ("centroid_speed_px_per_frame", 0.30),
    ("occlusion_crossings_per_sample", 0.50),
)
MOTION_AXES = ("horizontal_step_rms_per_sqrt_frame", "vertical_speed_rms_px_per_frame",
               "crossing_horizontal_shift_px", "crossing_horizontal_shift_per_sqrt_frame")


def crossing_indices(centers, present, timeline):
    indices = np.flatnonzero(present)
    before, after = indices[:-1], indices[1:]
    upper = np.abs(centers[:, 0] - 7) <= 3
    lower = np.abs(centers[:, 0] - 24) <= 3
    opposite_edges = (upper[before] & lower[after]) | (lower[before] & upper[after])
    gap = timeline[after] - timeline[before]
    crossing = opposite_edges & (after > before + 1) & (gap >= 8)
    return before[crossing], after[crossing]


def occlusion_crossings(centers, present, timeline):
    """Count disappearances followed by a detection across the central band."""
    crossings = []
    for sequence, detected in zip(centers, present, strict=True):
        before, after = crossing_indices(sequence, detected, timeline)
        crossings.extend(timeline[after] - timeline[before])
    return len(crossings) / len(centers), np.mean(crossings) if crossings else np.nan


def detected_centers(truth, forecasts, *, threshold=0.5, minimum_area=3):
    visible = truth != 0.5
    blobs = (forecasts >= threshold) & visible[None]
    rows = blobs.sum(axis=-1, dtype=np.int32)
    columns = blobs.sum(axis=-2, dtype=np.int32)
    area = rows.sum(axis=-1, dtype=np.int32)
    y = rows @ np.arange(truth.shape[-2], dtype=np.int32)
    x = columns @ np.arange(truth.shape[-1], dtype=np.int32)
    centers = np.stack((y, x), axis=-1) / np.maximum(1, area)[..., None]
    return centers, area >= minimum_area


def motion_scores(truth, forecasts, timeline, *, threshold=0.5, minimum_area=3, include_axes=False):
    centers, presence = detected_centers(truth, forecasts, threshold=threshold, minimum_area=minimum_area)
    reference_presence = (truth == 1).sum(axis=(-2, -1)) >= minimum_area
    return trajectory_scores(centers, presence, reference_presence, timeline, include_axes=include_axes)


def trajectory_scores(centers, presence, reference_presence, timeline, *, include_axes=False):
    """Score centroids already measured on a decoded pixel lattice."""
    speed = np.linalg.norm(np.diff(centers, axis=1), axis=-1) / np.diff(timeline)
    repeated_detections = presence[:, 1:] & presence[:, :-1]
    crossings, gap = occlusion_crossings(centers, presence, timeline)
    result = {
        "predicted_visible_presence": presence.mean(),
        "true_visible_presence": reference_presence.mean(),
        "consecutive_visible_pairs": repeated_detections.sum(),
        "centroid_speed_px_per_frame": speed[repeated_detections].mean() if repeated_detections.any() else np.nan,
        "occlusion_crossings_per_sample": crossings,
        "occlusion_crossing_gap_frames": gap,
    }
    if include_axes:
        result.update(zip(MOTION_AXES, axis_statistics(centers, presence, timeline), strict=True))
    return result


def axis_statistics(centers, presence, timeline):
    adjacent = presence[:, 1:] & presence[:, :-1]
    intervals = np.diff(timeline)[None, :]
    squared_motion = np.diff(centers, axis=1) ** 2
    horizontal = (squared_motion[..., 1] / intervals)[adjacent]
    vertical = (squared_motion[..., 0] / intervals ** 2)[adjacent]
    offsets, scaled_offsets = [], []
    for sequence, visible in zip(centers, presence, strict=True):
        before, after = crossing_indices(sequence, visible, timeline)
        displacement = np.abs(sequence[after, 1] - sequence[before, 1])
        offsets.extend(displacement)
        scaled_offsets.extend(displacement / np.sqrt(timeline[after] - timeline[before]))
    return (
        np.sqrt(horizontal.mean()) if len(horizontal) else np.nan,
        np.sqrt(vertical.mean()) if len(vertical) else np.nan,
        np.mean(offsets) if offsets else np.nan,
        np.mean(scaled_offsets) if scaled_offsets else np.nan,
    )
