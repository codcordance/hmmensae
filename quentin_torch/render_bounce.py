"""Render held-out bounce trajectories side by side with FFmpeg."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


SIZE = (2160, 1080)
FPS = 30
PANEL = 450
ORIGINS = (106, 592, 1118, 1604)
FRAME_Y = 316
BACKGROUND = "#101922"
PAPER = "#edf2f5"
MUTED = "#a8bbca"
GRID = "#384c5b"
TRUTH = "#7fdacb"
MODEL = "#ffbb7c"


def render(output):
    metrics = json.loads((output / "metrics.json").read_text())
    with np.load(output / "heldout.npz") as dataset:
        truth, velocity, horizontal = (dataset[key] for key in ("truth", "velocity", "x"))
        forecast, conditioning = dataset["forecast"], dataset["conditioning"]
        predicted_bounces = dataset["predicted_bounces"]
        observed, radius = int(dataset["observed"]), float(dataset["radius"])
    n = truth.shape[1]
    flips = np.pad(np.diff(np.sign(velocity), axis=1) != 0, ((0, 0), (1, 0)))
    # Pick examples by approach direction and timing in the reference simulator.
    candidates = flips[:, observed + 5:observed + 12].any(axis=1)
    clips = [int(np.flatnonzero(candidates & (velocity[:, observed - 1] * side > 0))[0])
             for side in (1, -1)]
    predictions = np.concatenate((conditioning, forecast), axis=1)
    all_flips = np.concatenate((flips[:, :observed], predicted_bounces), axis=1)

    fonts = Path("/usr/share/fonts/truetype/dejavu")
    regular = fonts / "DejaVuSans.ttf"
    bold = fonts / "DejaVuSans-Bold.ttf"
    font = {size: ImageFont.truetype(str(regular), size) for size in (17, 20, 23, 27)}
    strong = {size: ImageFont.truetype(str(bold), size) for size in (21, 26, 34, 65)}
    base = Image.new("RGB", SIZE, BACKGROUND)
    d = ImageDraw.Draw(base)
    d.text((106, 46), "Learning to bounce", fill=PAPER, font=strong[65])
    d.text((110, 135), "Held-out trajectories · 1,024 × 1,024 · 262,144 training frames",
           fill=MUTED, font=font[27])
    d.line((106, 191, 2054, 191), fill=GRID, width=2)
    for group, (clip, title) in enumerate(zip(clips, ("Upper wall", "Lower wall"), strict=True)):
        left = ORIGINS[2 * group]
        right = ORIGINS[2 * group + 1]
        d.text((left, 211), title, fill=PAPER, font=strong[34])
        d.text((left + 1, 278), "Simulator", fill=TRUTH, font=strong[21])
        d.text((right + 1, 278), "Learned dynamics", fill=MODEL, font=strong[21])
        for x in (left, right):
            d.rounded_rectangle((x, FRAME_Y, x + PANEL, FRAME_Y + PANEL), radius=14,
                                fill="#172730", outline=GRID, width=2)
            for at in (FRAME_Y + PANEL // 4, FRAME_Y + PANEL // 2, FRAME_Y + 3 * PANEL // 4):
                d.line((x + 2, at, x + PANEL - 2, at), fill="#233843", width=1)
        d.text((left, 803), "Vertical position", fill=MUTED, font=font[20])
        top, bottom = 846, 984
        x_at = np.linspace(left, right + PANEL, n)
        d.line((left, top, right + PANEL, top), fill=GRID, width=1)
        d.line((left, bottom, right + PANEL, bottom), fill=GRID, width=1)
        for at in range(top, bottom, 12):
            d.line((x_at[observed], at, x_at[observed], min(at + 5, bottom)), fill=MUTED, width=1)
        for values, color in ((truth, TRUTH), (predictions, MODEL)):
            y_at = bottom - values[clip] * (bottom - top)
            d.line(list(zip(x_at, y_at, strict=True)), fill=color, width=2)
        d.text((left, 995), "1", fill=MUTED, font=font[17])
        d.text((x_at[observed] + 4, 995), "65", fill=MUTED, font=font[17])
        d.text((right + PANEL, 995), "576", fill=MUTED, font=font[17], anchor="ra")

    diameter = 2 * radius * PANEL
    disk = Image.new("L", (int(diameter) + 4, int(diameter) + 4), 0)
    native = Image.new("L", (128, 128), 0)
    ImageDraw.Draw(native).ellipse((8, 8, 119, 119), fill=255)
    disk = native.resize(disk.size, Image.Resampling.LANCZOS)
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "-",
               "-c:v", "libx264", "-threads", "4", "-pix_fmt", "yuv420p", "-crf", "18",
               "-movflags", "+faststart", str(output / "learned-bounce-1024.mp4")]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for t in range(n):
            frame = base.copy()
            d = ImageDraw.Draw(frame)
            color = TRUTH if t < observed else MODEL
            stage = "CONDITIONING" if t < observed else "AUTONOMOUS FORECAST"
            count = f"{t + 1:02d} / {observed}" if t < observed else f"{t - observed + 1:03d} / {n - observed}"
            d.text((2054, 71), stage, fill=color, font=strong[26], anchor="ra")
            d.text((2054, 114), count, fill=PAPER, font=font[23], anchor="ra")
            for group, clip in enumerate(clips):
                for col, (values, bounces, tint) in enumerate(((truth, flips, TRUTH),
                                                               (predictions, all_flips, color))):
                    x = ORIGINS[2 * group + col]
                    cy = FRAME_Y + (1 - values[clip, t]) * PANEL
                    cx = x + float(horizontal[clip, 0]) * PANEL
                    impacts = np.flatnonzero(bounces[clip, max(0, t - 4):t + 1])
                    if len(impacts):
                        edge = FRAME_Y if values[clip, t] > .5 else FRAME_Y + PANEL
                        d.line((x + 14, edge, x + PANEL - 14, edge), fill=tint, width=3)
                    frame.paste(tint, (round(cx - disk.width / 2), round(cy - disk.height / 2),
                                       round(cx - disk.width / 2) + disk.width,
                                       round(cy - disk.height / 2) + disk.height), disk)
                start, end = ORIGINS[2 * group], ORIGINS[2 * group + 1] + PANEL
                cursor = start + (end - start) * t / (n - 1)
                d.line((cursor, 843, cursor, 985), fill=PAPER, width=2)
            process.stdin.write(frame.tobytes())
            if t == observed + 9:
                frame.save(output / "bounce-preview.png")
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    print(f"Rendered {n} frames from held-out clips {clips} ({metrics['selected_precision'].upper()}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
