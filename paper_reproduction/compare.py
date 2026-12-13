"""Render three PyTorch draws at native pixel values, enlarged without interpolation."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from .data import ROOT
from .evaluate import height


def font(size):
    family = font_manager.FontProperties(family=["Latin Modern Roman", "DejaVu Serif"])
    return ImageFont.truetype(font_manager.findfont(family), size)


def read(path):
    with np.load(path) as archive:
        if int(archive["last_observed"]) != 60 or "shared_draw" not in archive:
            raise ValueError("Regenerate the shared rollout with ./run torch --checkpoint ...")
        truth_TYX = archive["truth_0"]
        # Retain the original illustrated draw first. Add the first two alternatives in file order.
        samples_STYX = archive["forecast_0"][[3, 0, 1]]
        if samples_STYX.shape != (3, 317, 32, 32) or not np.isfinite(samples_STYX).all():
            raise ValueError(f"Invalid forecasts in {path}")
        np.testing.assert_allclose(
            samples_STYX[:, :61], np.broadcast_to(samples_STYX[0, :61], samples_STYX[:, :61].shape), atol=1e-5
        )
        return truth_TYX, samples_STYX


def render(truth_TYX, samples_STYX, panel=None):
    """Align the same simulator trace with each draw on a fixed time scale."""
    visible_TYX = truth_TYX != 0.5
    panels = [truth_TYX, *samples_STYX]
    series = [height(pixels_TYX, visible_TYX) for pixels_TYX in panels]
    title, label, tick = font(46), font(36), font(30)
    length = len(truth_TYX)
    left, right = 194, 1858

    def x(t):
        return round(left + t * (right - left) / (length - 1))

    def y(i, value):
        return round(792 + i * 172 - value * 138 / 31)

    base = Image.new("L", (1920, 1200 + (panel.height if panel else 0)), 255)
    if panel:
        base.paste(panel, (0, 1200))
        ImageDraw.Draw(base).line((32, 1200, 1888, 1200), fill=185, width=2)
    draw = ImageDraw.Draw(base)
    for i, name in enumerate(("Simulator", "Sample 1", "Sample 2", "Sample 3")):
        draw.text((252 + 472 * i, 41), name, font=title, fill=0, anchor="mm")
    draw.text((32, 590), "Height (pixels)", font=label, fill=0, anchor="lm")
    draw.line((346, 590, 402, 590), fill=128, width=6)
    draw.text((418, 590), "Simulator", font=tick, fill=25, anchor="lm")
    draw.ellipse((649, 583, 663, 597), fill=0)
    draw.text((680, 590), "Sample", font=tick, fill=0, anchor="lm")
    for i in range(3):
        draw.text((32, y(i, 15.5)), f"#{i + 1}", font=label, fill=0, anchor="lm")
        for value in (0, 16, 31):
            draw.line((left, y(i, value), right, y(i, value)), fill=222, width=2)
            draw.text((left - 20, y(i, value)), str(value), font=tick, fill=65, anchor="rm")
        for pos in range(y(i, 31), y(i, 0), 14):
            draw.line((x(60.5), pos, x(60.5), pos + 7), fill=100, width=3)
    for frame in (1, 31, 61, 93, 125, 157, 189, 221, 253, 285, length):
        draw.text((x(frame - 1), 1171), str(frame), font=tick, fill=65, anchor="mm")

    # Draw only past detections. No line spans a gap inside the occluder.
    for t in range(length):
        for i in range(3):
            ref = series[0][t]
            if np.isfinite(ref):
                if t and np.isfinite(series[0][t - 1]):
                    draw.line((x(t - 1), y(i, series[0][t - 1]), x(t), y(i, ref)), fill=128, width=5)
                draw.ellipse((x(t) - 2, y(i, ref) - 2, x(t) + 2, y(i, ref) + 2), fill=128)
            value = series[i + 1][t]
            if np.isfinite(value):
                cy = y(i, value)
                draw.ellipse((x(t) - 3, cy - 3, x(t) + 3, cy + 3), fill=0)
        if t < 40:
            continue
        canvas = base.copy()
        overlay = ImageDraw.Draw(canvas)
        for i, pixels_TYX in enumerate(panels):
            image = Image.fromarray(np.rint(pixels_TYX[t].clip(0, 1) * 255).astype("uint8"))
            canvas.paste(image.resize((448, 448), Image.Resampling.NEAREST), (28 + 472 * i, 82))
        phase = "Shared conditioning" if t < 61 else "Autonomous generation"
        overlay.text((1470, 590), phase, font=label, fill=0, anchor="rm")
        overlay.text((1888, 590), f"Frame {t + 1} / {length}", font=label, fill=0, anchor="rm")
        for i in range(3):
            overlay.line((x(t), y(i, 31), x(t), y(i, 0)), fill=165, width=2)
            value = series[i + 1][t]
            if np.isfinite(value):
                cy = y(i, value)
                overlay.ellipse((x(t) - 6, cy - 6, x(t) + 6, cy + 6), fill=0)
        yield canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", type=Path, help="Override the example rollout")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--boxplot-csv", type=Path, help="Reuse a previous Monte Carlo evaluation")
    group.add_argument("--boxplots", action="store_true", help="Evaluate ten fits from results/mc-systematic")
    parser.add_argument("--output", type=Path, default=ROOT / "results/compare.gif")
    args = parser.parse_args()
    panel = None
    if args.boxplots or args.boxplot_csv:
        from .evaluate import evaluate, plot_boxplots, read_summary

        directory = ROOT / "results/mc-systematic"
        directory.mkdir(parents=True, exist_ok=True)
        stats = read_summary(args.boxplot_csv) if args.boxplot_csv else evaluate(directory)
        panel = plot_boxplots(directory / "boxplots.png", *stats)
    example = "results/mc-systematic/10002" if panel is not None else "results/torch"
    truth_TYX, samples_STYX = read(args.torch or ROOT / example / "rollout.npz")
    frames = render(truth_TYX, samples_STYX, panel)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    next(frames).save(
        args.output,
        save_all=True,
        append_images=frames,
        loop=0,
        duration=[80] * 20 + [450] + [80] * 255 + [650],
        optimize=False,
    )


if __name__ == "__main__":
    main()
