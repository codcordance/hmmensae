# Section 5.3 · Implementation differences

We keep the authors’ convolutional encoder and decoder, 32-unit GRU and 128-dimensional latent state. Both implementations process the same 100,000 frames at 32 × 32 pixels, with 40 lags, 5 proposal particles and 20 model particles.

| Implementation | Changes | Time on an RTX 5050 Laptop GPU |
| --- | --- | ---: |
| [Authors’ script](https://bitbucket.org/amastrot/ovsmc/) | Unmodified TensorFlow eager execution. The run produced NaNs late in training. | 11 h 37 min 47 s |
| [TensorFlow/Keras](tf/) | We trace the updates in FP64 and compute the Bernoulli score from logits when probabilities round to 0 or 1. Time includes recovery. | 2 h 17 min 25 s |
| [PyTorch](torch/) | We use FP32 with TF32 kernels, CUDA Graph replay and fused Adam. We compute the Bernoulli score directly from logits throughout. | 4 min 15 s |

PyTorch imports the initial Keras weights, reorders the GRU gates and preserves Keras’s repeated Adam updates for shared parameters. The runs use different initialization seeds and training draws.

PyTorch was **32× faster** than the stabilized TensorFlow run, saving **2 h 13 min**. This comparison includes the change in precision.
