"""Linear readouts from frozen OVSMC checkpoints, whole-video splits."""

import csv
import sys

import numpy as np
import torch
from paper_reproduction.data import moving_agent
from scipy.stats import rankdata

from net.filter import load_checkpoint, proposer
from net.reseaux import construire_reseaux

torch.set_num_threads(1)
B, T, warm = 240, 32, 64
rng = np.random.default_rng(53901)
images = []
positions = []
for i in range(B):
    off = int(rng.integers(100, 500))
    a, b = moving_agent(off + warm + T + 1, 720000 + i)
    images.append(a[off:])
    positions.append(b[off:])
images = np.stack(images)
pos = np.stack(positions)
visible = (images[:, warm:-1] == 2).any((-1, -2))
up = np.diff(pos[:, warm - 1 : -1, 1], axis=1) > 0
targets = np.stack([visible, up, pos[:, warm:-1, 0], pos[:, warm:-1, 1] / 5], -1)
# Interleaved times within a clip are always kept in the same split.
clip = np.repeat(np.arange(B), T)
split = [clip < 128, (clip >= 128) & (clip < 176), clip >= 176]
visible = visible.ravel()
targets = targets.reshape(-1, 4)
images = torch.from_numpy(images).float().mul_(0.5)
noise = torch.tensor(rng.standard_normal((warm + T, B, 128)), dtype=torch.float32)
h0 = torch.tensor(rng.standard_normal((B, 32)), dtype=torch.float32)
indices = np.arange(B * T).reshape(B, T)


# Randomized simulator phase prevents absolute time from predicting position.
def auc(y, p):
    k = y.sum()
    return (
        (rankdata(p)[y == 1].sum() - k * (k + 1) / 2) / (k * (len(y) - k))
        if 0 < k < len(y)
        else np.nan
    )


def measure(y, p, j):
    if j < 2:
        return auc(y, p)
    return 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def probe(feats):
    rows = []
    preds = {}
    for group, mask, cols in [
        ("visible", visible, [1, 2, 3]),
        ("hidden", ~visible, [1, 2, 3]),
    ]:
        tr, va, te = [m & mask for m in split]
        Y = targets[tr][:, cols]
        mean = Y.mean(0)
        for name, z in feats.items():
            z = z.double().numpy()
            v = z[tr]
            # Exact constant-image control. Center with training rows only.
            s = v.std(0)
            s[s < 1e-8] = 1
            X = (z - v.mean(0)) / s
            X[:, np.ptp(v, axis=0) < 1e-8] = 0
            xt = X[tr]
            a = xt.T @ xt / len(xt)
            b = xt.T @ (Y - mean) / len(xt)
            alphas = [1e-5, 0.001, 0.1, 1, 10, 100]
            ws = np.stack(
                [np.linalg.solve(a + alpha * np.eye(len(a)), b) for alpha in alphas]
            )
            loss = ((X[va] @ ws + mean - targets[va][:, cols]) ** 2).mean(1)
            choose = loss.argmin(0)
            pred = (
                X[te] @ np.stack([ws[i, :, k] for k, i in enumerate(choose)], 1) + mean
            )
            preds[group + "_" + name] = pred.astype("f")
            for k, j in enumerate(cols):
                y = targets[te, j]
                p = pred[:, k]
                rows.append(
                    dict(
                        group=group,
                        feature=name,
                        target=["presence", "up", "horizontal", "height"][j],
                        metric="AUC" if j < 2 else "R2",
                        score=measure(y, p, j),
                        rmse=np.sqrt(np.mean((p - y) ** 2)),
                        alpha=alphas[choose[k]],
                        n=len(y),
                        width=z.shape[1],
                    )
                )
    return rows, preds


def recurrent(nets, phi, code, h):
    return nets["gru"](torch.cat([phi, code], 1)[:, None], h[None].contiguous())[1][0]


# Encode every distinct 32 x 32 frame once with frozen batch norm.
imgs, inv = np.unique(
    images[:, :-1]
    .numpy()
    .reshape(-1, 1024)
    .astype("float32")
    .view("V4096")
    .reshape(-1),
    return_inverse=True,
)
uniq = torch.from_numpy(imgs.view("float32").reshape(-1, 1, 32, 32))
ix = torch.from_numpy(inv.reshape(B, -1))


@torch.inference_mode()
def one(path):
    net = construire_reseaux("cpu")
    load_checkpoint(net, path)
    for m in net.values():
        m.eval()
    codes = torch.cat([net["encodeur"](v) for v in uniq.split(256)])[ix]
    h = h0
    states = []
    for i in range(warm + T):
        c = codes[:, i]
        mu, sd = proposer(net, h, c)
        x = mu + sd * noise[i]
        if i >= warm:
            states.append((c, x, h))
        h = recurrent(net, net["transformation_latente"](x), c, h)
    feats = {
        k: torch.stack(v, 1).flatten(0, 1)
        for k, v in zip(["encoder", "x", "h"], zip(*states))
    }
    feats["full"] = torch.cat([feats["h"], feats["x"]], 1)
    rows, _ = probe(feats)

    return rows


if __name__ == "__main__":
    rows = one(sys.argv[1])
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
