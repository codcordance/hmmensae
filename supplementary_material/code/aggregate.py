"""Recompute the tuning figure's input tables from the CUDA runs."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t, ttest_rel


def read(run, metric):
    return json.loads((Path("results") / run / (metric + ".json")).read_text())["error"]


def write(path, rows):
    with open(path, "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    # Keep the published ordering and display labels. Recompute all numbers.
    labels = ["panel", "label", "factor", "value", "reference"]
    rows = [
        {k: r[k] for k in labels}
        for r in csv.DictReader(open("records/ablations_paired.csv"))
    ]

    def series(row):
        key, val = row["factor"], row["value"]
        if key == "prior":
            return np.array([read(f"reference_{i:02}", "prior") for i in range(8)])
        if key in ["reference", "native"]:
            prefix = key
        else:
            if key in ["N", "L", "D", "H", "W"]:
                val = int(float(val))
            if key == "lr":
                val = float(val)
            prefix = f"{key}{val}"
        return np.array([read(f"{prefix}_{i:02}", "eval") for i in range(8)])

    reference = {r["factor"]: series(r) for r in rows if r["reference"] == "True"}
    tests = []
    for r in rows:
        a = series(r)
        r.update({f"seed{i}": v for i, v in enumerate(a)})
        r.update(delta=0, lower=0, upper=0, p=1, holm=1)
        if r["reference"] == "True":
            continue
        b = reference["native" if r["factor"] in ("H", "D") else "reference"]
        valid = np.isfinite(a + b)
        d = (a - b)[valid]
        if len(d) < 2:
            raise ValueError(r["label"])
        width = d.std(ddof=1) * t.ppf(0.975, len(d) - 1) / np.sqrt(len(d))
        r.update(
            delta=d.mean(),
            lower=d.mean() - width,
            upper=d.mean() + width,
            p=ttest_rel(a[valid], b[valid]).pvalue,
        )
        tests.append(r)
    prev = 0
    for i, r in enumerate(sorted(tests, key=lambda r: r["p"])):
        prev = max(prev, min(1, r["p"] * (len(tests) - i)))
        r["holm"] = prev
    write("results/ablations_paired.csv", rows)
    weights = np.random.default_rng(42).multinomial(20, [0.05] * 20, 10000) / 20
    history = []
    for step in range(10000, 1000001, 10000):
        a = np.array([read(f"curve_{i:02}", f"eval{step}") for i in range(20)])
        lo, hi = np.quantile(weights @ a, [0.025, 0.975])
        history.append(
            dict(
                frames=step,
                mean=a.mean(),
                low95=lo,
                high95=hi,
                **{f"seed{i}": v for i, v in enumerate(a)},
            )
        )
    write("results/default_steps.csv", history)


if __name__ == "__main__":
    summarize()
