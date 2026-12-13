"""Render a filtered prefix and an autonomous forecast from the frozen tunnel model."""

from functools import lru_cache

import numpy as np
import torch
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont

from .filter import propagate, resample
from .model import fold

K, T = 61, 200


@torch.no_grad()
def forecast(model, obs_K, seen_K, particles, bootstrap):
    """Filter K observations, then propagate each resampled phase independently."""
    state = torch.rand(particles) * 2, torch.zeros(particles)
    clouds = []
    for obs, visible in zip(obs_K, seen_K, strict=True):
        state = propagate(model, state, obs, visible, particles, bootstrap)
        phase_N, logw_N = state
        clouds.append(torch.stack((fold(phase_N), logw_N.softmax(0))))

    torch.manual_seed(635)
    initial_N = phase_N[resample(logw_N, particles)]
    drift, noise, _ = model.parameters_physical()
    increments_FN = drift + noise * torch.randn(T - K, particles)
    future_FN = fold(initial_N + increments_FN.cumsum(0))
    return torch.stack(clouds).numpy(), future_FN.numpy()


def save_gif(path, model, obs_T, seen_T, truth_T, particles, bootstrap, panel=None):
    """Keep the test filter's random stream unchanged. Truth is only used for display."""
    with torch.random.fork_rng(devices=[]):
        clouds, future = forecast(model, obs_T[:K], seen_T[:K], particles, bootstrap)
    means = (clouds[:, 0] * clouds[:, 1]).sum(1)
    series = np.concatenate((means, future[:, 0]))

    def render(i):
        track = frame(
            i, truth_T.numpy(), obs_T.numpy(), seen_T.numpy(), clouds, future, series
        )

        if panel is None:
            return track
        canvas = Image.new("L", (track.width, track.height + panel.height), 255)
        canvas.paste(track)
        canvas.paste(panel, (0, track.height))
        ImageDraw.Draw(canvas).line((34, track.height, 1166, track.height), fill=185)
        return canvas

    render(0).save(
        path,
        save_all=True,
        append_images=(render(i) for i in range(1, T)),
        loop=0,
        duration=[90] * (K - 1) + [550] + [90] * (T - K - 1) + [1200],
        optimize=False,
    )


@lru_cache(None)
def font(size):
    return ImageFont.truetype(findfont("DejaVu Serif"), size)


def frame(i, y, obs, seen, clouds, future, series):
    """Only the horizontal coordinate of each particle represents its state."""
    particles = future.shape[1]
    auto = i >= K
    im = Image.new("L", (2400, 1440), 255)
    d = ImageDraw.Draw(im)

    def label(x, y, s, size=24, color=0, anchor="lm"):
        d.text((2 * x, 2 * y), s, font=font(2 * size), anchor=anchor, fill=color)

    def dot(x, y, r, color):
        d.ellipse((2 * (x - r), 2 * (y - r), 2 * (x + r), 2 * (y + r)), fill=color)

    def X(p):
        return 55 + 1090 * p

    label(34, 34, "Autonomous generation" if auto else "Conditioning", 29)
    label(1166, 34, f"Frame {i + 1} / {T}", 23, 0, "rm")
    d.rectangle((68, 136, 2332, 512), fill=0)
    d.line((110, 280, 2290, 280), fill=172, width=2)
    if seen[i]:
        dot(X(y[i]), 140, 11, 255)
    d.rectangle((2 * X(0.35), 136, 2 * X(0.65), 512), fill=98)
    label(600, 91, "Tunnel", 19, 255, "mm")
    if not auto and seen[i] and not 0.35 < obs[i] < 0.65:
        dot(X(obs[i]), 114, 5, 255)
        dot(X(obs[i]), 114, 3, 0)
    if auto:
        p = future[i - K]
        w = np.full(particles, 1 / particles)
    else:
        p, w = clouds[i]
    for j in np.argsort(w):
        lum = int(253 * min(1, (w[j] * 550) ** 0.5))
        if lum > 3:
            dot(
                X(p[j]),
                186 + (j * 47 % 59),
                1.55,
                min(255, lum + (98 if 0.35 <= p[j] <= 0.65 else 0)),
            )
    x = X(p[0] if auto else w @ p)
    d.polygon([(2 * x, 304), (2 * x - 15, 330), (2 * x + 15, 330)], fill=255)
    for u in [0, 0.35, 0.65, 1]:
        label(X(u), 276, str(u), 18, 65, "mm")
    dot(50, 315, 7, 0)
    label(69, 315, "Simulator", 21)
    d.polygon([(524, 614), (508, 644), (540, 644)], fill=0)
    label(282, 315, "Sample" if auto else "Filter mean", 21)
    if not auto and seen[i]:
        dot(493, 315, 6, 0)
        dot(493, 315, 4, 255)
        label(512, 315, "Observation", 21)
    label(
        1166,
        315,
        f"{particles:,} predictive particles"
        if auto
        else f"{particles:,} weighted particles",
        21,
        40,
        "rm",
    )

    def line(a, b, c, e, color=0, width=1):
        d.line((2 * a, 2 * b, 2 * c, 2 * e), fill=color, width=round(width * 2))

    def tx(t):
        return 80 + t * 1065 / (T - 1)

    def py(u):
        return 622 - u * 198

    split = tx(K - 0.5)
    line(34, 346, 1166, 346, 198)
    label((80 + split) / 2, 380, "Conditioning", 22, 0 if not auto else 105, "mm")
    label(
        (1145 + split) / 2, 380, "Autonomous generation", 22, 0 if auto else 105, "mm"
    )

    d.rectangle((160, 2 * py(0.65), 2290, 2 * py(0.35)), fill=239)
    for u in [0, 0.25, 0.5, 0.75, 1]:
        line(80, py(u), 1145, py(u), 209)
        label(65, py(u), f"{u:g}", 17, 65, "rm")
    for step in (1, 31, 61, 90, 120, 150, 180, 200):
        label(tx(step - 1), 647, str(step), 17, 45, "mm")
    for h in range(357, 627, 9):
        line(split, h, split, h + 5, 72, 1.5)
    line(tx(i), 414, tx(i), 624, 133)
    for j in range(1, i + 1):
        line(tx(j - 1), py(y[j - 1]), tx(j), py(y[j]), 127, 2.5)
    for j in range(i + 1):
        pos = series[j]
        dot(tx(j), py(pos), 3.7 if j == i else 2, 0)
    label(34, 693, "Position", 20)
    line(188, 693, 223, 693, 127, 2.5)
    label(236, 693, "Simulator", 19, 65)
    for x0 in [418, 428, 438]:
        dot(x0, 693, 2, 0)
    label(451, 693, "Filter mean until frame 61, then sample", 19)
    label(1166, 693, "Frame", 19, 60, "rm")
    return im.resize((1200, 720), Image.Resampling.LANCZOS)
