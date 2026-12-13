"""Save the seeded eager TensorFlow normals used by the public forecast loop."""

import argparse
import os
from pathlib import Path

import numpy as np

from run_moving_agent_graph import atomic_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tensorflow as tf

    tf.random.set_seed(0)
    hidden, latent = [], []
    for _ in range(5):
        hidden.append(tf.random.normal((1, 1, 32), dtype=tf.float64).numpy().reshape(32))
        latent.append(np.concatenate([tf.random.normal((1, 128), dtype=tf.float64).numpy() for _ in range(148)]))
    atomic_archive(args.output, dict(hidden=np.stack(hidden), latent=np.stack(latent), seed=0))


if __name__ == "__main__":
    main()
