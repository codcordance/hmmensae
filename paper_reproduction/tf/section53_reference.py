"""Export initial Keras networks and run the authors' OVSMC class with reproducible draws."""

import argparse
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np


NETWORKS = ("mu_x", "sigma_x", "phi_x", "mu_y", "phi_y", "gru", "mu_prop", "sigma_prop")
ROOT = Path(__file__).resolve().parents[2]


def export_networks(model, prefix="") -> dict:
    return {f"{prefix}{name}.{i}.{j}": value
            for name in NETWORKS for i, layer in enumerate(getattr(model, f"nn_{name}").layers)
            for j, value in enumerate(layer.get_weights())}


def sampling_tape(steps, seed):
    rng = np.random.default_rng(seed)
    return dict(
        h0=rng.standard_normal((20, 32)),
        z0=rng.standard_normal((20, 128)),
        u_prop=rng.random((steps, 5)),
        z_prop=rng.standard_normal((steps, 5, 128)),
        u_model=rng.random((steps, 20)),
        z_model=rng.standard_normal((steps, 20, 128)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", type=Path, default=ROOT / "results/video_seed_0.npz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if not args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(Path(__file__).parent / "upstream"))
    import tensorflow as tf
    from extra import Sampler
    from models import MovingAgentVRNN
    from particle_algorithms import OnlineVariationalParticleFilter
    from proposals import MovingAgentVRNNProposal

    if args.gpu and not tf.config.list_physical_devices("GPU"):
        raise SystemExit("TensorFlow GPU is unavailable")
    if not args.gpu:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    model = MovingAgentVRNN(dim_h=32, dim_enc=32, lag=40)
    initial = export_networks(model)
    duplicate_counts = np.array([len(values) - len({value.ref() for value in values})
                                 for values in (model.list_trainable(), model.list_trainable_proposal())])
    result = dict(initial, seed=args.seed, duplicate_counts=duplicate_counts,
                  initial_proposal_index=np.random.RandomState(args.seed).choice(5))

    if args.steps:
        with np.load(args.video, allow_pickle=False) as data:
            video = data["video"][:args.steps + 1]
        if len(video) != args.steps + 1:
            raise ValueError("Not enough video frames")
        model.set_data(video.astype(np.float64) * 0.5)
        generator = tf.keras.optimizers.Adam(learning_rate=1e-4)
        proposal = tf.keras.optimizers.Adam(learning_rate=1e-4)
        pf = OnlineVariationalParticleFilter(proposal, generator, model, MovingAgentVRNNProposal(model),
                                            Sampler(model), None, 5, 20)
        draws = sampling_tape(args.steps, args.seed + 10_000)
        uniforms = iter(value for pair in zip(draws["u_prop"], draws["u_model"], strict=True) for value in pair)
        normals = iter([draws["h0"], draws["z0"],
                        *(value for pair in zip(draws["z_prop"], draws["z_model"], strict=True) for value in pair)])

        def draw(values, shape, dtype):
            value = next(values)
            if tuple(shape) != value.shape:
                raise ValueError(f"Unexpected sample request {shape} vs {value.shape}")
            return tf.convert_to_tensor(value, dtype=dtype)

        start = perf_counter()
        with patch.object(tf.random, "normal", side_effect=lambda shape, dtype: draw(normals, shape, dtype)), \
             patch.object(tf.random, "uniform", side_effect=lambda shape, dtype: draw(uniforms, shape, dtype)):
            pf.run(show_progress_bar=True, verbose_frequency=0)
        elapsed = perf_counter() - start
        result.update(draws, video=video, particles=pf.xPart.numpy(), weights=pf.normWeights.numpy(),
                      proposal_elbo=np.array(pf.list_elbo_proposal), model_elbo=np.array(pf.list_elbo_model),
                      ess=pf.ess, elapsed=elapsed, training_device=pf.xPart.device)
        result.update(export_networks(model, "final."))
        print(f"{args.steps} controlled updates on {pf.xPart.device} in {elapsed:.2f}s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    print(f"Exported Keras networks. Repeated variable entries in model/proposal: {duplicate_counts}", flush=True)


if __name__ == "__main__":
    main()
