# Moving agent · Section 5.3

We reproduce the moving-agent experiment in [Mastrototaro and Olsson (2024)](https://proceedings.mlr.press/v235/mastrototaro24a.html). Both models learn from the same 100,000 frames at 32 × 32 pixels. They receive neither coordinates nor a bounce rule.

A convolutional encoder reads each frame. A 32-unit GRU tracks history, and a convolutional decoder predicts pixel probabilities from the recurrent state and a 128-dimensional latent sample. Each of the 99,999 online steps updates the proposal with 5 particles, then the generative model with 20. Both use Adam and replay up to 40 past frames.

## Training time

We timed one run per implementation on an NVIDIA GeForce RTX 5050 Laptop GPU.

| Implementation | Time | Execution |
| --- | ---: | --- |
| [Authors’ script](https://bitbucket.org/amastrot/ovsmc/) | 11 h 37 min 47 s | Unmodified eager execution. The run produced NaNs late in training. |
| [TensorFlow/Keras](tf/) | 2 h 17 min 25 s | FP64 and traced updates. We evaluate the Bernoulli score from logits when probabilities round to 0 or 1. Time includes recovery. |
| [PyTorch](torch/) | 4 min 15 s | FP32 with TF32 kernels, CUDA Graph replay, fused Adam and a Bernoulli score computed from logits. |

PyTorch saved **2 h 13 min** against the usable Keras reference, a **32× speedup**. This comparison includes the change in precision and excludes the failed eager run.

## Reading the GIF

PyTorch imports fresh Keras weights, reorders the GRU gates and preserves repeated Adam updates for shared parameters. The displayed Keras and PyTorch runs use initialization seeds 0 and 2 respectively. Their training draws differ.

The [GIF](data/compare.gif) shows the fourth of five draws on test clip 100, chosen to illustrate reappearance. Both models receive the same initial hidden draws and latent noise during generation. The panels show decoder probabilities enlarged without smoothing.

Across 300 test clips with five draws each, the agent was detectable in 46.9% of autonomous frames for Keras and 54.5% for PyTorch. Both models generate crossings, but their timing and bounce frequencies differ.

## Reproduce

Run the [main commands](../README.md#run) from the repository root. The launcher fetches the authors’ code at revision `0ff85a7`. Each environment has a `pyproject.toml`, a pinned Python version, a `uv.lock` and an exported `requirements.txt`. The TensorFlow GPU launcher also installs [CUDA 11 libraries](tf/cuda11-requirements.txt) locally.

Use `./run tf-original` for the unmodified script or `./run gif --sample 1` for another draw after training. For a short CPU check of the pipeline, run the following commands. These short runs do not reproduce the trained behavior.

```bash
./run tf --cpu --steps 43
./run torch --cpu --frames 45 --output results/cpu/torch
./run gif --keras results/cpu/tensorflow.npz --torch results/cpu/torch/paper.npz
```
