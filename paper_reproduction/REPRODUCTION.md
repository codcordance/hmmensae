# Section 5.3 · Implementation differences

We keep the authors’ convolutional encoder and decoder, 32-unit GRU and 128-dimensional latent state. All runs process the same 100,000 frames at 32 × 32 pixels, with 40 lags, 5 proposal particles and 20 model particles.

| Implementation | Changes | Training time |
| --- | --- | ---: |
| [Authors’ script](https://bitbucket.org/amastrot/ovsmc/) | Unmodified TensorFlow eager execution. The run produced NaNs late in training. | 11 h 37 min 47 s |
| [TensorFlow/Keras](tf/) | FP64 and traced updates. We score Bernoulli probabilities from logits when they round to 0 or 1. Time includes recovery. | 2 h 17 min 25 s |
| [PyTorch FP32](torch/) | CUDA Graph replay, TF32 kernels, fused Adam and Bernoulli scores computed from logits. | 4 min 06 s |
| **PyTorch mixed BF16** | We use BF16 for the encoder convolutions and convert their output back to FP32 before the recurrent update. | **3 min 12 s** |

On an RTX 5050 Laptop GPU, the mixed run took **22% less time** than FP32 and was **43× faster** than the stabilized Keras run. These are individual timings. PyTorch imports fresh Keras weights, reorders the GRU gates and preserves repeated Adam updates for shared parameters. The two PyTorch runs share initialization and sampling seeds. The Keras run uses different seeds.

## Training losses

![Training losses versus elapsed time on the left and differences from Keras at matched steps on the right](data/losses.png)

Each point averages about 2,000 updates. We interpolate elapsed seconds between logged times. The left panels use a logarithmic time axis. The right panels subtract the Keras loss over the same steps.

Similar losses can hide different motion. On 300 test clips, the agent reappeared on the same side in 49.9% of clear gaps for mixed BF16 and 48.4% for Keras, versus 0% for the simulator. We counted gaps of at least four frames with three consecutive detections immediately before and after each gap.

## Run

From the repository root, `./run torch` uses mixed precision on GPUs with native BF16 support and FP32 otherwise. After running both [implementations](../README.md#run), add the FP32 baseline to the figure with

```bash
./run torch --precision fp32 --output results/fp32
./run losses --torch results/fp32/model.pt --bf16 results/torch/model.pt
```
