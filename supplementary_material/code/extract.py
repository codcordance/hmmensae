import numpy as np
import torch
from paper_reproduction.data import moving_agent

from models import load
from net.filter import proposer

torch.set_num_threads(4)
rng = np.random.default_rng(413)
B = 160
pairs = []
for i in range(B):
    off = int(rng.integers(80, 400))
    pairs.append([v[off:] for v in moving_agent(off + 140, 340000 + i)])
img, pos = [np.stack(v) for v in zip(*pairs)]
img = img * 0.5
H0 = torch.Tensor(rng.standard_normal((B, 128)))
eps = torch.Tensor(rng.standard_normal((140, B, 256)))
idx = np.arange(60, 140, 4)


def flatten(v):
    return np.concatenate([v[:, i] for i in idx])


common = dict(
    img=flatten(img),
    pos=flatten(pos),
    up=np.concatenate([pos[:, i, 1] > pos[:, i - 1, 1] for i in idx]),
)


@torch.inference_mode()
def extract(name, path, h, d):
    net = load(name, path)
    codes = torch.cat(
        [
            net["encodeur"](v)
            for v in torch.Tensor(img).reshape(-1, 1, 32, 32).split(256)
        ]
    ).reshape(B, 140, 32)
    state = H0[:, :h].contiguous()
    states = []
    xs = []
    for t in range(140):
        mu, sd = proposer(net, state, codes[:, t])
        x = mu + sd * eps[t, :, :d]
        if t in idx:
            states.append(state.numpy())
            xs.append(x.numpy())
        state = net["gru"](
            torch.cat([net["transformation_latente"](x), codes[:, t]], 1)[:, None],
            state[None],
        )[1][0]
    feat = dict(
        cnn=flatten(codes.numpy()), h=np.concatenate(states), x=np.concatenate(xs)
    )
    for v in feat.values():
        assert np.isfinite(v).all() and len(v) == 3200
    np.savez("results/" + name + ".npz", **common, **feat)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--reference")
    p.add_argument("--tuned")
    args = p.parse_args()
    extract("reference_100k", args.reference, 32, 128)
    extract("tuned_900k", args.tuned, 128, 256)
