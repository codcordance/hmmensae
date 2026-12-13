"""Reference with the authors' TensorFlow networks and OVSMC updates in a graph.

The original benchmark is upstream/test_moving_agent.py. This runner exposes the
weights, draws and generated frames needed for controlled cross-framework tests.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from section53_reference import NETWORKS, ROOT, export_networks, sampling_tape


def restore_weights(model, values, prefix=""):
    for name in NETWORKS:
        for index, layer in enumerate(getattr(model, f"nn_{name}").layers):
            weights = layer.get_weights()
            if weights:
                layer.set_weights([values[f"{prefix}{name}.{index}.{j}"] for j in range(len(weights))])


def atomic_archive(path, values):
    temporary = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def generate_evaluation(model, paths, draw_archive=None, *, frames=148, last_observed=60,
                        seed=0, independent_draws=False):
    import tensorflow as tf

    sys.path.insert(0, str(ROOT))
    from paper_reproduction.data import forecast_draws

    result = {}
    if last_observed != 60:
        result["last_observed"] = np.int32(last_observed)
    if draw_archive is not None:
        result["forecast_draws_sha256"] = sha256(draw_archive.read_bytes()).hexdigest()
    model.lag = 1
    for index, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as data:
            truth = data["video"][:frames].astype(np.float64) * 0.5
        if not 0 <= last_observed < len(truth) - 1:
            raise ValueError(f"Conditioning cutoff must leave a forecast frame in {path}")
        model.set_data(truth)
        video_seed = seed + index if independent_draws else seed
        hidden_noise, latent_noise = forecast_draws(5, len(truth), seed=video_seed, archive=draw_archive)
        forecasts = []
        for hidden, latents in zip(hidden_noise, latent_noise, strict=True):
            draws = iter((hidden[None, None], *(value[None] for value in latents)))
            with patch.object(tf.random, "normal", side_effect=lambda shape, dtype: tf.convert_to_tensor(next(draws), dtype=dtype)):
                forecasts.append(model.generate_images(last_observed, 0, len(truth)))
        result[f"truth_{index}"] = truth
        result[f"forecast_{index}"] = np.stack(forecasts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", type=Path, default=ROOT / "results/video_seed_0.npz")
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=99_999)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--tape", action="store_true", help="Save deterministic common draws for a short run")
    parser.add_argument("--stabilize-endpoints", action="store_true",
                        help="Use Bernoulli logits only when the decoded probability rounds to an endpoint")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--report-every", type=int, default=500)
    parser.add_argument("--checkpoint-every", type=int, default=1_000)
    parser.add_argument("--evaluate", type=Path, action="append", default=[])
    parser.add_argument("--evaluation-draws", type=Path, help="Replay an exported set of generation draws")
    args = parser.parse_args()
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if min(args.steps, args.report_every, args.checkpoint_every) < 1:
        parser.error("steps and intervals must be positive")
    if args.tape and args.steps > 10_000:
        parser.error("the common draw archive is designed for short controls")
    import tensorflow as tf
    from tensorflow_probability import distributions

    if not args.cpu and not tf.config.list_physical_devices("GPU"):
        raise SystemExit("TensorFlow did not register a GPU")
    if args.cpu:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    sys.path.insert(0, str(Path(__file__).parent / "upstream"))
    from models import MovingAgentVRNN
    from particle_algorithms import OnlineVariationalParticleFilter
    from proposals import MovingAgentVRNNProposal

    random.seed(args.seed)
    tf.random.set_seed(args.seed)
    model = MovingAgentVRNN(dim_h=32, dim_enc=32, lag=40)
    with np.load(args.initial, allow_pickle=False) as weights:
        restore_weights(model, weights)
        monitor = int(weights["initial_proposal_index"]) if "initial_proposal_index" in weights else 4
    result = dict(seed=args.seed, initial_proposal_index=monitor, **export_networks(model))
    with np.load(args.video, allow_pickle=False) as data:
        frames = data["video"][:args.steps + 1]
    if frames.shape != (args.steps + 1, 32, 32):
        parser.error("insufficient video frames")
    video = tf.constant(frames)
    rng = tf.random.Generator.from_seed(args.seed)
    tape = sampling_tape(args.steps, args.seed) if args.tape else {}

    # One traced update replaces the original Python monitoring loop. The
    # update logic still calls the published propagate and log-weight kernels.
    generator = tf.keras.optimizers.Adam(learning_rate=1e-4, jit_compile=False)
    proposal = tf.keras.optimizers.Adam(learning_rate=1e-4, jit_compile=False)
    pf = OnlineVariationalParticleFilter(proposal, generator, model, MovingAgentVRNNProposal(model),
                                        None, None, 5, 20)
    train_model = model.list_trainable()
    train_proposal = model.list_trainable_proposal()
    generator.build(train_model)
    proposal.build(train_proposal)
    optimizers = (generator, proposal)
    configuration = json.dumps(dict(seed=args.seed, tape_steps=args.steps if args.tape else None, cpu=args.cpu,
                                    video=sha256(args.video.read_bytes()).hexdigest(),
                                    initial=sha256(args.initial.read_bytes()).hexdigest()), sort_keys=True)
    checkpoint = args.output.with_suffix(".checkpoint.npz")
    original_bernoulli = distributions.Bernoulli

    def stabilized_bernoulli(*, probs):
        # With the decoder activation temporarily linear, its output is a logit.
        logits = probs
        probabilities = tf.math.sigmoid(logits)
        interior = (probabilities > 0) & (probabilities < 1)
        safe = tf.where(interior, probabilities, tf.constant(0.5, dtype=probabilities.dtype))

        def log_prob(observation):
            label = tf.broadcast_to(tf.cast(observation, logits.dtype), tf.shape(logits))
            logit_score = -tf.nn.sigmoid_cross_entropy_with_logits(labels=label, logits=logits)
            return tf.where(interior, original_bernoulli(probs=safe).log_prob(label), logit_score)

        return SimpleNamespace(log_prob=log_prob)

    def advance(particles, weights, window, u_proposal, z_proposal, u_model, z_model):
        model.y = tf.cast(window, tf.float64) * 0.5
        index = window.shape[0] - 1
        bins = tf.math.cumsum(weights)

        def update(uniform, noise, log_count, variables, optimizer):
            parents = tf.stop_gradient(tf.gather(particles, tf.searchsorted(bins, uniform), axis=0))
            with tf.GradientTape() as gradient_tape:
                with patch.object(tf.random, "normal", return_value=noise):
                    children = model.propagate(parents, index)
                if args.stabilize_endpoints:
                    with patch.object(model.nn_mu_y.layers[-1], "activation", tf.keras.activations.linear), \
                         patch.object(distributions, "Bernoulli", stabilized_bernoulli):
                        log_weights = pf.compute_log_weights(parents, children, index)
                else:
                    log_weights = pf.compute_log_weights(parents, children, index)
                maximum = tf.stop_gradient(tf.reduce_max(log_weights))
                objective = maximum + tf.math.log(tf.reduce_sum(tf.math.exp(log_weights - maximum))) - log_count
                loss = -objective
            optimizer.apply_gradients(zip(gradient_tape.gradient(loss, variables), variables))
            return children, log_weights, objective

        _, _, proposal_elbo = update(u_proposal, z_proposal, pf.logL, train_proposal, proposal)
        children, log_weights, model_elbo = update(u_model, z_model, pf.logN, train_model, generator)
        next_weights = tf.nn.softmax(log_weights)
        ess = tf.math.reciprocal(20 * tf.reduce_sum(tf.square(next_weights)))
        return children, next_weights, tf.stack((proposal_elbo, model_elbo, ess))

    compiled = tf.function(advance, autograph=False)
    model.y = tf.cast(video[:1], tf.float64) * 0.5
    if args.tape:
        initial = iter((tf.constant(tape["h0"]), tf.constant(tape["z0"])))
        with patch.object(tf.random, "normal", side_effect=lambda shape, dtype: next(initial)):
            particles, log_weights = model.initialize_particle_filter(20)
        tape_tensors = {key: tf.constant(value) for key, value in tape.items()}
    else:
        particles, log_weights = model.initialize_particle_filter(20)
    weights = tf.nn.softmax(log_weights)
    trace = [tf.stack((log_weights[monitor] - pf.logL, tf.reduce_logsumexp(log_weights) - pf.logN,
                       tf.constant(0, tf.float64)))]
    stored = []
    timings = []
    first_step, previous_elapsed = 1, 0.0
    if checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as saved:
            if saved["configuration"].item() != configuration:
                parser.error("the checkpoint is from another configuration")
            first_step = int(saved["step"]) + 1
            if first_step > args.steps + 1:
                parser.error("the checkpoint is beyond the requested horizon")
            restore_weights(model, saved)
            for i, optimizer in enumerate(optimizers):
                for j, variable in enumerate(optimizer.variables()):
                    variable.assign(saved[f"optimizer.{i}.{j}"])
            rng.state.assign(saved["rng"])
            particles = tf.constant(saved["particles"])
            weights = tf.constant(saved["weights"])
            stored.append(saved["metrics"])
            previous_elapsed = float(saved["elapsed"])
            timings = saved["timings"].tolist() if "timings" in saved else [[first_step - 1, previous_elapsed]]
            trace = []
    started = perf_counter()
    if args.stabilize_endpoints:
        print(f"Stable Bernoulli endpoints enabled from update {first_step}", flush=True)
    for step in range(first_step, args.steps + 1):
        if args.tape:
            draws = (tape_tensors[name][step - 1] for name in ("u_prop", "z_prop", "u_model", "z_model"))
        else:
            draws = (rng.uniform([5], dtype=tf.float64), rng.normal([5, 128], dtype=tf.float64),
                     rng.uniform([20], dtype=tf.float64), rng.normal([20, 128], dtype=tf.float64))
        update = compiled if step >= 40 else advance
        particles, weights, values = update(particles, weights, video[max(0, step - 40):step + 1], *draws)
        trace.append(values)
        report = step % args.report_every == 0 or step == args.steps
        save = step % args.checkpoint_every == 0 or step == args.steps
        if report or save:
            diagnostics = tf.stack(trace).numpy()
            if not np.isfinite(diagnostics).all():
                offset = np.flatnonzero(~np.isfinite(diagnostics).all(axis=1))[0]
                raise RuntimeError(f"Nonfinite diagnostics at step {step - len(diagnostics) + 1 + offset}")
            elapsed = previous_elapsed + perf_counter() - started
            timings.append((step, elapsed))
            if report:
                print(f"{step}/{args.steps} | {elapsed:.2f} s | ELBO and ESS {diagnostics.mean(axis=0)}", flush=True)
            stored.append(diagnostics)
            trace = []
            if save:
                values = export_networks(model)
                values.update({f"optimizer.{i}.{j}": variable.numpy() for i, optimizer in enumerate(optimizers)
                               for j, variable in enumerate(optimizer.variables())})
                atomic_archive(checkpoint, dict(values, configuration=configuration, step=step, elapsed=elapsed,
                                                rng=rng.state.numpy(), particles=particles.numpy(), weights=weights.numpy(),
                                                timings=np.asarray(timings), metrics=np.concatenate(stored)))
    result.update(tape, timings=np.asarray(timings), metrics=np.concatenate(stored), particles=particles.numpy(), weights=weights.numpy(),
                  elapsed=previous_elapsed + perf_counter() - started, training_device=particles.device,
                  stable_bernoulli_endpoints=args.stabilize_endpoints)
    if args.tape:
        result["video"] = frames
    result.update(export_networks(model, "final."))
    result.update(generate_evaluation(model, args.evaluate, args.evaluation_draws))
    atomic_archive(args.output, result)


if __name__ == "__main__":
    main()
