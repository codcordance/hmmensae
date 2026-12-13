# Moving agent · Section 5.3

Both implementations process the same 100,000 frames at 32 × 32 pixels. A convolutional encoder reads the image, a 32-unit GRU tracks history, and a convolutional decoder predicts pixel probabilities from a 128-dimensional latent sample and the recurrent state. The networks receive neither coordinates nor a bounce rule.

Each of the 99,999 online steps updates the proposal with 5 particles, then the generative model with 20. Both use Adam and replay up to 40 past frames.

## Training time

Measured on one NVIDIA GeForce RTX 5050 Laptop GPU. These are individual runs.

| Implementation | Time | Changes |
| --- | ---: | --- |
| [Authors’ TensorFlow script](https://bitbucket.org/amastrot/ovsmc/) | 11 h 37 min 47 s | Unmodified eager execution. The run produced NaNs late in training. |
| TensorFlow / Keras graph | 2 h 17 min 25 s | FP64, traced updates and a stable Bernoulli score at rounded probability endpoints. Includes recovery. |
| PyTorch | 4 min 15 s | FP32 with TF32 kernels, CUDA Graph replay, fused Adam and a Bernoulli score computed from logits. |

PyTorch saved **2 h 13 min per run** against the usable Keras reference, about **32× faster**. The comparison includes the change in precision. The failed eager run is excluded from the speedup.

## Reading the comparison

The launcher fetches the authors’ code at revision `0ff85a7`. PyTorch imports fresh Keras weights, reorders the GRU gates and preserves Keras’s repeated Adam updates for shared parameters. The displayed fits use initialization seeds 0 and 2 for Keras and PyTorch respectively. Training draws differ.

The GIF shows draw 4 of 5 on the same test clip (seed 100), chosen to show reappearance. Both models receive the same initial hidden draws and latent noise during generation. The panels display decoder probabilities enlarged without smoothing. Across 300 test clips with five draws each, the agent was detectable in 46.9% of autonomous frames for Keras and 54.5% for PyTorch. Both learn to cross the occluder, but their timing and bounce frequencies differ.

Use `./run gif --sample 1` to see another draw. For short CPU checks, use `./run torch --cpu --frames 45 --output results/check` and `./run tensorflow --cpu --steps 43` then `./run gif --keras results/cpu/tensorflow.npz --torch results/check/paper.npz`. Run `./run tensorflow-original` to execute the unmodified script.
