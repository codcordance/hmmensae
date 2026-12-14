"""Recompute the probe table from the 20 frozen reference runs."""

import csv
import multiprocessing as mp
import sys
from pathlib import Path

from probe import one


def measure(job):
    step, seed, path = job
    rows = one(path)
    return [
        [step, seed, r["group"], r["target"], r["feature"], r["score"]]
        for r in rows
        if r["target"] in ("height", "up")
        and (r["feature"] != "full" or step <= 40000 or step % 50000 == 0)
    ]


def series(paths, output, workers):
    with mp.get_context("fork").Pool(workers) as pool, open(output, "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", "seed", "group", "target", "feature", "score"])
        for i, rows in enumerate(pool.imap(measure, paths)):
            writer.writerows(rows)
            if (i + 1) % 100 == 0:
                print(i + 1, flush=True)


if __name__ == "__main__":
    paths = [
        (t, s, Path(f"results/curve_{s:02d}/s{t}.pt"))
        for t in range(10000, 1000001, 10000)
        for s in range(20)
    ]
    series(paths, "results/probes.csv", int(sys.argv[1]) if len(sys.argv) > 1 else 4)
