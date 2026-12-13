"""Render one matched draw at native pixel values, enlarged without interpolation."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from .data import ROOT


def font(size):
    family = font_manager.FontProperties(family=["Latin Modern Roman", "DejaVu Serif"])
    return ImageFont.truetype(font_manager.findfont(family), size)


def read(path, sample):
    with np.load(path) as archive:
        if int(archive.get("last_observed", 60)) != 60:
            raise ValueError("Expected 61 conditioning frames")
        truth_TYX = archive["truth_0"]
        pixels_TYX = archive["forecast_0"][sample]
        if pixels_TYX.shape != (148, 32, 32) or not np.isfinite(pixels_TYX).all():
            raise ValueError(f"Invalid forecasts in {path}")
        return truth_TYX, pixels_TYX


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keras", type=Path, default=ROOT / "results/tensorflow.npz")
    parser.add_argument("--torch", type=Path, default=ROOT / "results/torch/paper.npz")
    parser.add_argument("--sample", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/compare.gif")
    args = parser.parse_args()
    truth_TYX, keras_TYX = read(args.keras, args.sample - 1)
    reference_TYX, torch_TYX = read(args.torch, args.sample - 1)
    np.testing.assert_array_equal(reference_TYX, truth_TYX)
    title, small = font(29), font(23)
    frames = []
    # Show the final 21 conditioning frames and the entire autonomous rollout.
    start = 40
    for t, panels in enumerate(zip(truth_TYX, keras_TYX, torch_TYX, strict=True)):
        if t < start:
            continue
        canvas = Image.new("L", (864, 386), 255)
        draw = ImageDraw.Draw(canvas)
        for i, (label, pixels_YX) in enumerate(zip(("Simulator", "TensorFlow", "PyTorch"), panels)):
            left = 24 + i * 280
            draw.text((left + 128, 31), label, font=title, fill=0, anchor="mm")
            image = Image.fromarray(np.rint(pixels_YX.clip(0, 1) * 255).astype("uint8"))
            canvas.paste(image.resize((256, 256), Image.Resampling.NEAREST), (left, 58))
        cut = 24 + round(816 * (61 - start) / (148 - start))
        draw.line((24, 334, 840, 334), fill=210, width=4)
        draw.line((24, 334, 24 + round(816 * (t + 1 - start) / (148 - start)), 334), fill=0, width=4)
        draw.line((cut, 326, cut, 342), fill=0, width=2)
        label = "Conditioning" if t < 61 else "Autonomous generation"
        draw.text((24, 361), label, font=small, fill=0, anchor="lm")
        draw.text((840, 361), f"Frame {t + 1} / 148", font=small, fill=0, anchor="rm")
        frames.append(canvas)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[80] * (60 - start) + [450] + [80] * 86 + [650],
        optimize=False,
    )


if __name__ == "__main__":
    main()
