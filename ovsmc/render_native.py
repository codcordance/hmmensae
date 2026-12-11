"""Render native forecasts with a synchronized comparison of visible height."""

import argparse
import subprocess
from functools import lru_cache
from math import ceil, floor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import find_peaks

import torch

from .data import agent_positions
from .spatial import NativeVideo, radial_centers

WIDTH, HEIGHT = 1920, 1080
PANEL = 510
LEFT, RIGHT, TOP = 280, 1130, 183
PLOT_LEFT, PLOT_TOP, PLOT_RIGHT, PLOT_BOTTOM = 156, 773, 1768, 984


@lru_cache(None)
def face(size, weight="regular"):
    path = Path.home() / ".local/share/fonts/latin-modern" / f"lmroman10-{weight}.otf"
    fallback = "DejaVuSerif-Bold.ttf" if weight == "bold" else "DejaVuSerif.ttf"
    return ImageFont.truetype(str(path) if path.is_file() else fallback, size)


def visible_turns(h, edge):
    y = h if edge == "upper" else 1 - h
    visible = np.flatnonzero(np.isfinite(y))
    runs = np.split(visible, np.flatnonzero(np.diff(visible) != 1) + 1)
    return [
        int(run[j])
        for run in runs
        if len(run) >= 5
        for j in find_peaks(y[run], height=0.85, prominence=0.04, distance=15, wlen=17)[
            0
        ]
        if j >= 2 and j < len(run) - 2
    ]


def quantized_native(geometry, resolution):
    """Evaluate native probabilities on all pixels that can round above zero."""
    scale = resolution / 32
    y, x, r = torch.as_tensor(geometry)
    reach = (
        float(r) + 2.6
    )  # Outside this box the sigmoid rounds to zero in an 8-bit image.
    y0 = max(0, floor((float(y) - reach + 0.5) * scale - 0.5))
    y1 = min(resolution, ceil((float(y) + reach + 0.5) * scale - 0.5) + 1)
    x0 = max(0, floor((float(x) - reach + 0.5) * scale - 0.5))
    x1 = min(resolution, ceil((float(x) + reach + 0.5) * scale - 0.5) + 1)
    rows = ((torch.arange(y0, y1) + 0.5) / scale - 0.5)[:, None]
    columns = ((torch.arange(x0, x1) + 0.5) / scale - 0.5)[None, :]
    distance = ((rows - y).square() + (columns - x).square() + 0.01).sqrt()
    pixels = np.zeros((resolution, resolution), dtype=np.uint8)
    pixels[y0:y1, x0:x1] = (
        (255 * (2.5 * (r - distance)).sigmoid()).round().byte().numpy()
    )
    block = resolution // 32
    pixels[8 * block : 24 * block, block : 31 * block] = 128
    return pixels


def display(scene, geometry, t, size=PANEL):
    actual = np.array([0, 128, 255], dtype=np.uint8)[scene.image(t)]
    decoded = quantized_native(geometry[t], scene.resolution)
    return [
        Image.fromarray(a).resize((size, size), Image.Resampling.LANCZOS)
        for a in (actual, decoded)
    ]


def visible_height(centers, present):
    return np.where(present, 1 - (centers[..., 0] + 0.5) / 32, np.nan)


class HeightPlot:
    """Draw visible pixel centroids up to the video frame on screen."""

    def __init__(self, simulator, forecast, last_observed):
        size = len(simulator)
        self.columns = np.linspace(PLOT_LEFT, PLOT_RIGHT, size).round().astype(int)
        self.last_observed = last_observed
        self.tracks = []
        for series, color, width in (
            (simulator, "#777777", 4),
            (forecast, "#080808", 4),
        ):
            visible = np.flatnonzero(np.isfinite(series))
            runs = np.split(visible, np.flatnonzero(np.diff(visible) != 1) + 1)
            self.tracks.append(
                (series, color, width, [run for run in runs if len(run)])
            )

    @staticmethod
    def row(height):
        return PLOT_BOTTOM - round(height * (PLOT_BOTTOM - PLOT_TOP))

    def draw_axes(self, draw):
        observed_edge = self.columns[self.last_observed]
        draw.text(
            (PLOT_LEFT, 718),
            "Height of the visible agent",
            font=face(31, "bold"),
            fill="black",
        )
        draw.text((PLOT_LEFT, 750), "Scene units", font=face(17), fill="#444444")
        draw.rectangle(
            (PLOT_LEFT, PLOT_TOP, observed_edge, PLOT_BOTTOM), fill="#eeeeee"
        )
        for height, label in (
            (0, "0"),
            (0.25, "1.25"),
            (0.5, "2.5"),
            (0.75, "3.75"),
            (1, "5"),
        ):
            row = self.row(height)
            draw.line((PLOT_LEFT, row, PLOT_RIGHT, row), fill="#dedede")
            draw.text(
                (PLOT_LEFT - 13, row), label, font=face(20), fill="#333333", anchor="rm"
            )
        draw.line((PLOT_LEFT, PLOT_TOP, PLOT_LEFT, PLOT_BOTTOM), fill="#757575")
        draw.line((PLOT_LEFT, PLOT_BOTTOM, PLOT_RIGHT, PLOT_BOTTOM), fill="#757575")
        draw.line((observed_edge, PLOT_TOP, observed_edge, PLOT_BOTTOM), fill="#aaaaaa")
        draw.text(
            ((PLOT_LEFT + observed_edge) // 2, PLOT_BOTTOM + 10),
            "Observed",
            font=face(19),
            fill="#555555",
            anchor="mt",
        )
        for name, color, x in (
            ("Simulator", "#777777", 1380),
            ("Model", "#080808", 1570),
        ):
            draw.line((x, 742, x + 44, 742), fill=color, width=4)
            draw.text((x + 52, 740), name, font=face(24), fill="#282828", anchor="lm")
        future = len(self.columns) - self.last_observed - 1
        spacing = 64 if future > 128 else 20
        ticks = tuple(range(0, future - spacing // 2, spacing)) + (future,)
        for step in ticks:
            column = self.columns[self.last_observed + step]
            draw.line((column, PLOT_BOTTOM, column, PLOT_BOTTOM + 8), fill="#757575")
            draw.text(
                (column, PLOT_BOTTOM + 10),
                str(step),
                font=face(19),
                fill="#333333",
                anchor="mt",
            )
        draw.text((PLOT_LEFT, 1041), "Autonomous step", font=face(21), fill="#333333")
        draw.text(
            (PLOT_RIGHT, 1041),
            "Gaps mark frames with no visible foreground.",
            font=face(21),
            fill="#444444",
            anchor="ra",
        )

    def draw_frame(self, draw, frame):
        column = self.columns[frame]
        draw.line((column, PLOT_TOP + 1, column, PLOT_BOTTOM), fill="#a7a7a7", width=2)
        for series, color, width, runs in self.tracks:
            for run in runs:
                stop = np.searchsorted(run, frame, side="right")
                points = [(self.columns[i], self.row(series[i])) for i in run[:stop]]
                if len(points) > 1:
                    draw.line(points, fill=color, width=width)
                elif points:
                    draw.point(points[0], fill=color)
            if np.isfinite(series[frame]):
                row = self.row(series[frame])
                draw.ellipse(
                    (column - 5, row - 5, column + 5, row + 5),
                    fill=color,
                    outline="white",
                )


def render(archive, output, training_frames=None):
    torch.set_num_threads(3)
    output.parent.mkdir(exist_ok=True, parents=True)
    with np.load(archive) as f:
        geometry = f["geometry"]
        resolution, seed, offset, last = (
            int(f[k]) for k in ("resolution", "seed", "offset", "last_observed")
        )
    scene = NativeVideo(
        agent_positions(offset + len(geometry[0]), seed)[offset:], resolution
    )
    center, present = radial_centers(geometry, resolution)
    y = visible_height(center, present)
    count = 0
    for sample in range(len(geometry)):
        times = {
            edge: visible_turns(y[sample, last + 1 :], edge)
            for edge in ("upper", "lower")
        }
        if all(times.values()):
            count = sample
            break
    path = geometry[count]
    subtitle = f"{resolution:,} × {resolution:,} native pixels"
    if training_frames is not None:
        subtitle += f" · {training_frames:,} training frames"
    subtitle += f" · sample {count + 1}"
    visible_tp = {
        edge: [
            x
            for x in visible_turns(y[count, last + 1 :], edge)
            if 4 <= x < len(path) - last - 5
        ]
        for edge in ("upper", "lower")
    }

    still = Image.new("RGB", (1600, 768), "white")
    d = ImageDraw.Draw(still)
    d.text(
        (39, 28),
        "Wall rebounds in native forecasts",
        font=face(55, "bold"),
        fill="black",
    )
    d.text((40, 103), subtitle, font=face(29), fill="#333")
    d.line((39, 154, 1559, 154), fill="black", width=2)
    for row, edge in enumerate(("upper", "lower")):
        if not visible_tp[edge]:
            continue
        y0 = 181 + 284 * row
        d.text(
            (40, y0 + 65),
            f"{edge.capitalize()} wall",
            font=face(33, "bold"),
            fill="black",
        )
        center = visible_tp[edge][0]
        for j, step in enumerate(center + np.array([-4, -2, 0, 2, 4])):
            x0 = 291 + 246 * j
            d.text(
                (x0, y0),
                f"Step {int(step) + 1}",
                font=face(24, "bold" if j == 2 else "regular"),
                fill="black",
            )
            _, pred = display(scene, path, int(step) + last + 1, 208)
            if j == 2:
                d.rectangle(
                    (x0 - 3, y0 + 36, x0 + 210, y0 + 249), outline="black", width=2
                )
            still.paste(pred, (x0, y0 + 39))
    still.save(output.with_suffix(".png"), optimize=True)

    reference_height = visible_height(*scene.centers())
    plot = HeightPlot(reference_height, y[count], last)
    base = Image.new("RGB", (WIDTH, HEIGHT), "white")
    d = ImageDraw.Draw(base)
    d.text((48, 14), "Learning to bounce", font=face(54, "bold"), fill="black")
    d.text((50, 82), subtitle, font=face(32), fill="#383838")
    d.line((48, 132, 1872, 132), fill="black", width=2)
    d.text((LEFT, 136), "Simulator", font=face(37, "bold"), fill="black")
    d.text((RIGHT, 136), "Model forecast", font=face(37, "bold"), fill="black")
    plot.draw_axes(d)
    temp = output.with_suffix(".part.mp4")
    with subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{WIDTH}x{HEIGHT}",
            "-framerate",
            "18",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temp),
        ],
        stdin=subprocess.PIPE,
    ) as encoder:
        for t in range(len(path)):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            for x, image in zip((LEFT, RIGHT), display(scene, path, t), strict=True):
                frame.paste(image, (x, TOP))
                draw.rectangle(
                    (x - 1, TOP - 1, x + PANEL, TOP + PANEL), outline="#707070"
                )
            phase = "Observed" if t <= last else "Autonomous"
            step = t + 1 if t <= last else t - last
            total = last + 1 if t <= last else len(path) - last - 1
            draw.text(
                (1870, 64),
                f"{phase} · {step}/{total}",
                anchor="ra",
                font=face(35, "bold"),
                fill="black",
            )
            plot.draw_frame(draw, t)
            payload = frame.tobytes()
            for _ in range(18 if t in (0, last, len(path) - 1) else 1):
                encoder.stdin.write(payload)
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, encoder.args)
    temp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--training-frames",
        type=int,
        help="Label the number of frames used to train the checkpoint",
    )
    args = parser.parse_args()
    render(args.archive, args.output, args.training_frames)
