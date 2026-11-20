"""Execute the public script verbatim and export its in-memory results."""

import argparse
from pathlib import Path
import runpy
import sys
from time import perf_counter, time

import numpy as np

from run_moving_agent_graph import atomic_archive
from section53_reference import export_networks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent / "upstream/test_moving_agent.py"
    sys.path.insert(0, str(source.parent))
    started_wall, started = time(), perf_counter()
    original = runpy.run_path(str(source), run_name="__main__")
    elapsed_wall, elapsed_monotonic = time() - started_wall, perf_counter() - started
    particle_filter = original["pf"]
    truth, *forecasts = original["y_gen_many"]
    metrics = np.column_stack((np.asarray(particle_filter.list_elbo_proposal),
                               np.asarray(particle_filter.list_elbo_model),
                               particle_filter.ess))
    model = original["model"]
    atomic_archive(args.output, dict(metrics=metrics, elapsed=elapsed_wall,
                                     elapsed_monotonic=elapsed_monotonic, truth_0=truth,
                                     forecast_0=np.stack(forecasts), training_device=particle_filter.xPart.device,
                                     **export_networks(model, "final.")))
    print(f"Public script completed {len(metrics) - 1} updates in {elapsed_wall:.2f} s wall time", flush=True)


if __name__ == "__main__":
    main()
