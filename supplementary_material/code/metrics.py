import csv

import numpy as np
import torch
from paper_reproduction.data import moving_agent
from scipy.signal import find_peaks

from net.filter import parametres_transition, proposer


@torch.inference_mode()
def generate(nets, prefix, hidden, noise, *, consume=None, prior=False):
    """Inputs have shapes [B,T,H,W], [B,S,memory] and [B,S,T+F,latent]."""
    batch, samples, length, _ = noise.shape
    h = hidden.flatten(0, 1)
    draws = noise.flatten(0, 1)
    encoder = nets["encodeur"]
    observed = prefix.shape[1]
    inputs = prefix.flatten(0, 1)[:, None]
    if consume is None:
        codes = encoder(inputs).reshape(batch, observed, 32)
    else:
        codes = torch.cat([encoder(x) for x in inputs.split(4)]).reshape(
            batch, observed, 32
        )
    codes = codes.repeat_interleave(samples, dim=0)
    frames = []
    for t in range(length):
        if t < observed:
            encoded = codes[:, t]
            mu, sigma = (
                parametres_transition(nets, h) if prior else proposer(nets, h, encoded)
            )
        else:
            mu, sigma = parametres_transition(nets, h)
        z = mu + sigma * draws[:, t]
        features = nets["transformation_latente"](z)
        pixels = nets["decodeur"](torch.cat((features, h), -1)).sigmoid()
        if consume is None:
            frames.append(pixels[:, 0])
        else:
            consume(t, pixels[:, 0])
        if t >= observed:
            encoded = encoder(pixels)
        inputs = torch.cat((features, encoded), -1)
        _, state = nets["gru"](inputs[:, None], h[None].contiguous())
        h = state[0]
    if consume is not None:
        return None
    return torch.stack(frames, 1).reshape(batch, samples, length, *prefix.shape[-2:])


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


def turn_counts(centers, present):
    """Require evidence of a reversal on both sides of a near-wall extremum."""
    tracks = np.where(present, 1 - (centers[..., 0] + 0.5) / 32, np.nan)
    counts = np.zeros((len(tracks), 2), dtype=int)
    for sample, height in enumerate(tracks):
        visible = np.flatnonzero(np.isfinite(height))
        runs = np.split(visible, np.flatnonzero(np.diff(visible) != 1) + 1)
        for run in runs:
            if len(run) < 5:
                continue
            for edge, direction in enumerate((height, 1 - height)):
                peaks, _ = find_peaks(
                    direction[run], height=0.85, prominence=0.04, distance=15, wlen=17
                )
                counts[sample, edge] += np.count_nonzero(
                    (peaks >= 2) & (peaks < len(run) - 2)
                )
    return counts


def events(samples):
    top = (samples[..., :8, :] >= 0.5).sum((-2, -1)) >= 3
    bot = (samples[..., 24:, :] >= 0.5).sum((-2, -1)) >= 3
    labels = top.astype(int) - bot + 3 * (top & bot)
    pairs = []
    for z in labels:
        seen = np.flatnonzero(z)
        for i, j in zip(seen[:-1], seen[1:]):
            if j - i <= 4 or i < 2 or j + 2 >= len(z) or max(z[i], z[j]) > 1:
                continue
            if np.all(z[i - 2 : i + 1] == z[i]) and np.all(z[j : j + 3] == z[j]):
                pairs.append(z[i] == z[j])
    return len(pairs), sum(pairs)


def scores(truth, samples):
    # Score stable returns across the occluder, missed turns, and off-wall false turns.
    a = truth[61:]
    b = samples[:, 61:]
    centers, present = detected_centers(a, b)
    delta = np.abs(np.diff(centers, axis=1))
    seen = present[:, 1:] & present[:, :-1]
    d = delta[seen]
    turns = turn_counts(centers, present)
    gaps, same = events(b)
    speeds = np.linalg.norm(d, axis=1)
    y = centers[:, :, 0]
    # A significant reversal away from either wall is a false bounce.
    windows = np.lib.stride_tricks.sliding_window_view(y, 5, axis=1)
    valid = np.lib.stride_tricks.sliding_window_view(present, 5, axis=1).all(-1)
    mid = windows[:, :, 2]
    bad = (
        valid
        & (mid >= 5)
        & (mid <= 26)
        & (((mid - windows[:, :, 0]) * (mid - windows[:, :, 4])) >= 2)
    )
    return dict(
        n=len(b),
        presence=present.mean(),
        speed=speeds.mean() if len(d) else np.nan,
        vertical=d[:, 0].mean() if len(d) else np.nan,
        horizontal=d[:, 1].mean() if len(d) else np.nan,
        gaps=gaps,
        same=same,
        both=(turns.min(1) > 0).mean(),
        false_turns=bad.sum() / len(b),
        turns=turns.sum() / len(b),
        brier=np.square((b.mean(0) - a)[a != 0.5]).mean(),
        agent=samples[:, :61][:, truth[:61] == 1].mean(),
    )


def assess(nets, path, start=41000, size=300, prior=False):
    for net in nets.values():
        net.eval()
    h = nets["gru"].hidden_size
    d = nets["transition_mu"].out_features
    rows = []
    for j in range(0, size, 25):
        clips = []
        states = []
        draws = []
        for i in range(start + j, start + min(size, j + 25)):
            offset = int(np.random.default_rng(i + 50000).integers(0, 300))
            clips.append(moving_agent(148 + offset, i)[0][offset:] * 0.5)
            rng = np.random.default_rng(i + 100000)
            states.append(rng.standard_normal((5, h)))
            draws.append(rng.standard_normal((5, 148, d)))
        args = [
            torch.as_tensor(np.stack(a), device="cuda", dtype=torch.float32)
            for a in (clips, states, draws)
        ]
        pred = generate(nets, args[0][:, :61], *args[1:], prior=prior).cpu().numpy()
        assert np.isfinite(pred).all()
        for truth, samples in zip(clips, pred):
            rows.append(dict(clip=start + len(rows), **scores(truth, samples)))
    with open(path, "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


keys = ("vertical", "horizontal", "both", "gaps", "same", "presence")
terms = ("vertical", "horizontal", "both", "crossings", "same", "visibility")


def score(a, truth):
    v, h, b, g, s, p = (a[k] for k in keys)
    vt, ht, bt, gt, st, pt = (truth[k] for k in keys)

    def mae(x, y):
        return np.nanmean(abs(x - y)) / y.mean() if np.isfinite(x).any() else np.nan

    return np.array(
        [
            mae(v, vt),
            mae(h, ht),
            abs((b - bt).mean()),
            abs(((g - s) / a["n"]).mean() - gt.mean()) / gt.mean(),
            abs(s.sum() / g.sum() - st.sum() / gt.sum()) if g.sum() else np.nan,
            abs((p - pt).mean()),
        ]
    )


def motion_error(path, start=41000, size=300):
    """Compare per-clip CSV measurements with the same simulator clips."""
    a = np.genfromtxt(path, names=True, delimiter=",")
    assert np.array_equal(a["clip"], np.arange(start, start + size))
    truth = []
    for i in range(start, start + size):
        offset = int(np.random.default_rng(i + 50000).integers(0, 300))
        v = moving_agent(offset + 148, i)[0][offset:] * 0.5
        truth.append(scores(v, v[None]))
    components = score(a, {key: np.array([r[key] for r in truth]) for key in keys})
    return dict(error=float(components.mean()), **dict(zip(terms, components.tolist())))
