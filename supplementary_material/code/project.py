import multiprocessing as mp

import numpy as np
from sklearn.manifold import TSNE


def run(job):
    name, k = job
    a = np.load("results/" + name + ".npz")
    f = a[k] if k != "full" else np.column_stack([a["h"], a["x"]])
    X, inv = np.unique(f, axis=0, return_inverse=True)
    m = TSNE(
        perplexity=30,
        init="pca",
        learning_rate="auto",
        max_iter=1200,
        random_state=8,
        n_jobs=1,
    )
    xy = m.fit_transform(X)[inv.reshape(-1)]
    assert np.isfinite(xy).all()
    print("done", name, k, flush=True)
    return name, k, xy


if __name__ == "__main__":
    names = ["reference_100k", "tuned_900k"]
    with mp.get_context("fork").Pool(4) as pool:
        outputs = pool.map(
            run, [(n, k) for n in names for k in ("cnn", "x", "h", "full")]
        )
    for n in names:
        np.savez(
            "results/" + n + "-tsne.npz",
            **{k: xy for name, k, xy in outputs if name == n},
        )
