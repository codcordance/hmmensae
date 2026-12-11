"""Compose the actual predicted image arrays into a monochrome video."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from .model import OBSERVED, AUTONOMOUS
from .presentation import H, W, FPS, PANEL, PANEL_TOP, PANEL_X, base_canvas, font
from .verify_pixels import detect_turns


def plate(output, real, pred):
    canvas = Image.new("RGB", (1800, 1440), "white")
    painter = ImageDraw.Draw(canvas)
    painter.text((55, 35), "Native pixel forecasts", fill="black", font=font(76, "bold"))
    painter.text((55, 130), "The model emits a 2,048 × 2,048 gray level field for every autonomous frame.",
                 fill="#424242", font=font(33))
    painter.line((55, 183, 1740, 183), fill="black", width=2)
    for j, t in enumerate((1, 8, 32, 128, 512)):
        x = 316 + j * 286
        painter.text((x, 201), f"Step {t}", fill="black", font=font(35, "bold"))
        for case, name in enumerate(("Upper wall", "Lower wall")):
            for kind, data in enumerate((real, pred)):
                y = 256 + case * 592 + kind * 291
                if j == 0:
                    painter.text((55, y + 72), name, fill="black", font=font(36, "bold"))
                    caption = "Simulator" if kind == 0 else "Predicted pixels"
                    painter.text((55, y + 125), caption, fill="#444444", font=font(34, "italic"))
                img = Image.fromarray(data[case, OBSERVED+t-1]).resize((258, 258), Image.Resampling.LANCZOS)
                canvas.paste(img, (x, y))
    canvas.save(output / "pixel-forecast-stills.png", optimize=True)


def draw_trace(draw, a, b, trace, future, t):
    y, bottom = 1082, 1233
    draw.rectangle((a, y, b, bottom), outline="#d4d4d4")
    draw.rectangle((a+1, y+38, b-1, bottom-38), fill="#f2f2f2")
    x = np.linspace(a, b, len(trace))
    split = x[OBSERVED-1]
    for gy in range(y, bottom, 13):
        draw.line((split, gy, split, min(gy+8, bottom)), fill="#777777")
    for record, start, dashed in ((trace, 0, False), (future, OBSERVED-1, True)):
        for frame in range(start+1, t+1):
            if dashed and frame % 8 >= 5:
                continue
            values = record[frame-1:frame+1]
            if np.isfinite(values).all():
                coords = (x[frame-1], bottom - values[0]*(bottom-y), x[frame], bottom-values[1]*(bottom-y))
                draw.line(coords, fill="#545454" if dashed else "#151515", width=3)
    draw.line((x[t], y-2, x[t], bottom+2), fill="#898989", width=2)


def playback(output):
    real = np.load(output / "simulation.npy", mmap_mode="r")
    predicted = np.load(output / "generated.npy", mmap_mode="r")
    with np.load(output / "video-heights.npz") as measures:
        yt, yp = measures["simulator"], measures["forecast"]
    hits = [[detect_turns(z, True) | detect_turns(z, False) for z in data] for data in (yt, yp)]
    plate(output, real, predicted)
    base = base_canvas()
    d = ImageDraw.Draw(base)
    d.rectangle((90, 35, 1808, 257), fill="white")
    d.text((104, 43), "Learning to bounce", font=font(108, "bold"), fill="black")
    d.text((107, 195), "Pixel forecasts   ·   2,048 × 2,048 native output   ·   Two held-out clips",
           font=font(40), fill="#444444")
    for x in PANEL_X[1::2]:
        d.rectangle((x, 370, x+PANEL, 430), fill="white")
        d.text((x, 376), "Predicted pixels", font=font(35), fill="black")
    d.rectangle((104, 1315, 2456, 1412), fill="white")
    d.text((104, 1327), "Solid line for simulator, dashed line for forecast. Heights are measured from visible pixels.",
           font=font(34), fill="#111111")
    movie = output / "learned-pixel-forecasts.mp4"
    temp = movie.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{W}x{H}",
           "-framerate", str(FPS), "-i", "-", "-c:v", "libx264", "-threads", "4", "-preset", "fast",
           "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart", str(temp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for t in range(OBSERVED + AUTONOMOUS):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            conditioned = t < OBSERVED
            phase = "Observed" if conditioned else "Autonomous"
            step = t + 1 if conditioned else t-OBSERVED+1
            total = OBSERVED if conditioned else AUTONOMOUS
            draw.rectangle((1826, 80, 2456, 215), outline="black", width=2)
            draw.text((1870, 98), phase, font=font(53, "bold"), fill="black")
            draw.text((2410, 116), f"{step} / {total}", font=font(46), fill="black", anchor="ra")
            draw.text((1872, 164), f"Frame {t+1} of {OBSERVED + AUTONOMOUS}", font=font(27), fill="#444444")
            for case in range(2):
                xs = PANEL_X[case*2:case*2+2]
                for side, data in enumerate((real, predicted)):
                    x = xs[side]
                    frame.paste(Image.fromarray(data[case, t]), (x, PANEL_TOP))
                    if conditioned:
                        label = "Observation supplied" if side else "Simulator observation"
                    else:
                        n = int(hits[side][case][OBSERVED:t+1].sum())
                        label = f"{n} detected turn{'s' if n != 1 else ''}"
                    draw.text((x, 970), label, font=font(30), fill="#444444")
                draw_trace(draw, xs[0], xs[1]+PANEL, yt[case], yp[case], t)
            if t == OBSERVED + 6:
                frame.save(output / "pixel-forecast-preview.png", optimize=True)
            encoded = frame.tobytes()
            hold = 24 if t == 0 else 29 if t == OBSERVED-1 else 39 if t == OBSERVED+AUTONOMOUS-1 else 1
            for _ in range(hold):
                encoder.stdin.write(encoded)
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, cmd)
    temp.replace(movie)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    playback(args.output)


if __name__ == "__main__":
    main()
