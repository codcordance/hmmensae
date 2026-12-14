"""Small CPU checks for the benchmark and the alternative update rules."""

import numpy as np
import torch
from paper_reproduction.data import moving_agent

from grid import jobs
from metrics import generate, keys, score, scores
from models import load
from net import filter, keras


def test():
    torch.set_num_threads(1)
    cfg = list(jobs())
    assert len(cfg) == len({r["id"] for r in cfg}) == 872
    video = moving_agent(148, 100)[0].astype("float32") * 0.5
    a = scores(video, video[None])
    v = {k: np.array([a[k]]) for k in (*keys, "n")}
    np.testing.assert_allclose(score(v, v), 0)
    for name in ["reference_100k", "tuned_900k"]:
        nets = load(name)
        h = nets["gru"].hidden_size
        d = nets["transition_mu"].out_features
        frames = generate(
            nets,
            torch.Tensor(video[:2][None]),
            torch.zeros(1, 1, h),
            torch.zeros(1, 1, 5, d),
        )
        assert frames.shape == (1, 1, 5, 32, 32) and torch.isfinite(frames).all()
        for mode in (
            ["gruq"] if h == 128 else ["gruq", "grup", "bootstrap", "noresample"]
        ):
            keras.SCHEDULE = "warmcos" if h == 128 else None
            model = load(name)
            state = filter.entrainer(
                model,
                video[:5, ..., None],
                N=5,
                L=6 if h == 128 else 3,
                longueur_fenetre=2,
                mode=mode,
            )
            assert torch.isfinite(state["mesures"]).all()
    print("CPU checks passed")


if __name__ == "__main__":
    test()
