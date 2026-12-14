import argparse
import json
from pathlib import Path

import numpy as np
import torch
from paper_reproduction.data import moving_agent

from grid import jobs
from metrics import assess, motion_error
from net import filter, keras
from net.reseaux import construire_reseaux

torch.set_float32_matmul_precision("high")
torch.set_num_threads(1)


def run(c):
    tuned = c.get("tuned", False)
    keras.SCHEDULE = c.get("schedule")
    keras.DURATION = 999998 if tuned else 99998
    out = Path("results") / c["id"]
    out.mkdir(exist_ok=True, parents=True)
    if (out / "done.json").exists():
        return
    seed = c["seed"]
    torch.manual_seed(seed)
    nets = construire_reseaux("cuda", latent=c.get("D", 128), memory=c.get("H", 32))
    if not c.get("native"):
        with np.load(f"../../results/initial-{seed}.npz") as ar:
            keras.import_weights(nets, ar)
    count = c.get("frames", 100000)
    video = moving_agent(1000000 if tuned else count, seed)[0].astype("float32")[
        ..., None
    ]
    video *= 0.5

    def progress(step, m, d):
        with open(out / "history.csv", "a") as f:
            print(step, d, *m[-1000:].mean(0), sep=",", file=f)

    s = filter.entrainer(
        nets,
        video,
        nombre_images=count,
        mode=c.get("mode", "gruq"),
        resampling=c.get("method", "systematic"),
        graine=10000 + seed,
        N=c.get("N", 20),
        L=c.get("L", 5),
        longueur_fenetre=c.get("W", 40),
        taux_adam=c.get("lr", 0.0001),
        intervalle=1000,
        suivre=progress,
        checkpoint=out / "state.tmp",
        intervalle_checkpoint=50000 if tuned else 10000,
    )
    np.save(out / "updates.npy", s["mesures"].cpu().numpy())

    def evaluate(name, start=41000, size=300, prior=False):
        path = out / (name + ".csv")
        assess(nets, path, start=start, size=size, prior=prior)
        scores = motion_error(path, start, size)
        (out / (name + ".json")).write_text(json.dumps(scores))

    if tuned:
        evaluate("test", 881000)
    else:
        evaluate("eval", prior=c.get("mode") == "bootstrap")
        if c.get("reference"):
            evaluate("prior", prior=True)
    if count > 100000:
        for t in range(50000 if tuned else 10000, count + 1, 50000 if tuned else 10000):
            filter.load_checkpoint(nets, out / f"s{t}.pt")
            if tuned:
                evaluate(f"val{t}", 851000, 120)
            else:
                evaluate(f"eval{t}")
    (out / "done.json").write_text(json.dumps(c))


if __name__ == "__main__":
    configs = {j["id"]: j for j in jobs()}
    parser = argparse.ArgumentParser(description="Run one OVSMC configuration on CUDA.")
    parser.add_argument("job", nargs="?")
    key = parser.parse_args().job
    if not key:
        print(*configs, sep="\n")
    elif key in configs:
        run(configs[key])
    else:
        parser.error("Unknown configuration. Omit the argument to list jobs.")
