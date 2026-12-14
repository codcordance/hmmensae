from pathlib import Path

import numpy as np
import torch
from paper_reproduction.compare import font
from paper_reproduction.data import forecast_draws, moving_agent
from paper_reproduction.evaluate import height
from PIL import GifImagePlugin as gif
from PIL import Image, ImageDraw

from metrics import generate
from models import load

torch.set_num_threads(3)


def write(path, frames):
    tmp = path.with_suffix(".tmp")
    palette = bytes(v for v in range(256) for _ in range(3))
    with tmp.open("wb") as f:
        for t, frame in enumerate(frames):
            im = Image.frombytes("P", frame.size, frame.tobytes())
            im.putpalette(palette)
            if t == 0:
                for b in gif._get_global_header(im, dict(loop=0)):
                    f.write(b)
            gif._write_frame_data(
                f,
                im,
                (0, 0),
                dict(duration=500 if t == 60 else 800 if t == 316 else 80),
            )
        f.write(b";")
    with Image.open(tmp) as a:
        assert a.n_frames == 317
    tmp.replace(path)


def compare(truth, forecasts, labels, short, hd=False):
    frames = [truth, *forecasts]
    h = [height(a, truth != 0.5) for a in frames]
    base_im = Image.new("L", (1920, 1180), "white")
    draw = ImageDraw.Draw(base_im)
    title, text, tick = font(43), font(33), font(27)
    for i, label in enumerate(["Simulator", *labels]):
        draw.text((330 + 630 * i, 44), label, font=title, fill=0, anchor="mm")
    x = lambda t: round(206 + t * 1650 / 316)
    y = lambda i, v: round(905 + 182 * i - v * 4.45)
    for i in range(2):
        draw.text((25, y(i, 15)), short[i], font=text, fill=0, anchor="lm")
        for v in (0, 16, 31):
            draw.line((206, y(i, v), 1856, y(i, v)), fill=225, width=2)
            draw.text((185, y(i, v)), str(v), font=tick, fill=75, anchor="rm")
        for pos in range(y(i, 31), y(i, 0), 15):
            draw.line((x(60.5), pos, x(60.5), pos + 7), fill=80, width=3)
    for t in (0, 30, 60, 92, 124, 156, 188, 220, 252, 284, 316):
        draw.text((x(t), 1142), str(t + 1), font=tick, fill=40, anchor="mm")
    draw.text((28, 713), "Height (32 px grid)", font=text, fill=0, anchor="lm")
    draw.line((385, 713, 435, 713), fill=140, width=5)
    draw.text((450, 713), "Simulator", font=tick, fill=55, anchor="lm")
    draw.ellipse((635, 708, 646, 719), fill=0)
    draw.text((660, 713), "Model", font=tick, fill=0, anchor="lm")
    for t in range(317):
        for i in range(2):
            a = h[0][t]
            b = h[i + 1][t]
            if t and np.isfinite(a + h[0][t - 1]):
                draw.line(
                    (x(t - 1), y(i, h[0][t - 1]), x(t), y(i, a)), fill=130, width=5
                )
            if np.isfinite(b):
                draw.ellipse((x(t) - 3, y(i, b) - 3, x(t) + 3, y(i, b) + 3), fill=0)
        im = base_im.copy()
        pen = ImageDraw.Draw(im)
        for i, f in enumerate(frames):
            a = Image.fromarray(np.rint(f[t].clip(0, 1) * 255).astype("uint8"))
            im.paste(a.resize((576, 576), Image.Resampling.NEAREST), (42 + i * 630, 86))
        pen.text(
            (1320, 713),
            "Conditioning" if t < 61 else "Autonomous generation",
            font=text,
            fill=0,
            anchor="mm",
        )
        pen.text((1875, 713), f"Frame {t + 1} / 317", font=text, fill=0, anchor="rm")
        yield im


truth = moving_agent(317, 100)[0] * 0.5
ref = np.load("records/reference_draw.npz")["forecast"]
h, z = forecast_draws(
    5, 148, archive=Path("../..") / "paper_reproduction/data/paper_draws.npz"
)
z = np.concatenate([z, np.random.default_rng(100).standard_normal((5, 169, 128))], 1)[3]
rng = np.random.default_rng(550)


def forecast(h, z):
    net = load("tuned_900k")
    args = [
        torch.tensor(x, dtype=torch.float32)
        for x in (truth[:61][None], h[None, None], z[None, None])
    ]
    prediction = generate(net, *args).numpy()[0, 0]
    assert np.isfinite(prediction).all()
    return prediction


tuned = forecast(
    np.r_[h[3], rng.standard_normal(96)],
    np.column_stack([z, rng.standard_normal((317, 128))]),
)
write(
    Path("results/reference_vs_tuned.gif"),
    compare(
        truth, [ref, tuned], ["Reference · 100k", "Tuned · 900k"], ["Ref.", "Tuned"]
    ),
)
