# Section 5.3 · Implementation differences

We keep the authors’ convolutional encoder and decoder, 32-unit GRU and 128-dimensional latent state. All runs process the same 100,000 frames at 32 × 32 pixels, with 40 lags, 5 proposal particles and 20 model particles.

| Implementation | Changes | Training time |
| --- | --- | ---: |
| [Authors’ script](https://bitbucket.org/amastrot/ovsmc/) | Unmodified TensorFlow eager execution. The run produced NaNs late in training. | 11 h 37 min 47 s |
| [TensorFlow/Keras](tf/) | FP64 and traced updates. We score Bernoulli probabilities from logits when they round to 0 or 1. Time includes recovery. | 2 h 17 min 25 s |
| [PyTorch FP32](torch/) | CUDA Graph replay, TF32 kernels, fused Adam and Bernoulli scores computed from logits. | 4 min 06 s |
| **PyTorch mixed BF16** | We use BF16 for the encoder convolutions and convert their output back to FP32 before the recurrent update. | **3 min 12 s** |

On an RTX 5050 Laptop GPU, the mixed run took **22% less time** than FP32 and was **43× faster** than the stabilized Keras run. These are individual timings. PyTorch imports fresh Keras weights, reorders the GRU gates and preserves repeated Adam updates for shared parameters. The two PyTorch runs share initialization and sampling seeds. The Keras run uses different seeds.

## Resampling

The timings above and the loss curves below use the authors’ multinomial rule. Our PyTorch default now uses systematic resampling for both the five proposal draws and the twenty model draws. Each pass samples a fresh uniform offset and uses it to shift an evenly spaced grid on the cumulative particle weights.

Use `./run torch --resampling METHOD --output results/METHOD` with `systematic`, `multinomial`, `stratified` or `residual`. Multinomial sampling draws each parent independently. Stratified sampling draws a separate offset per stratum. Residual sampling assigns the integer part of each expected offspring count and draws the remaining parents from the fractional parts. We compute those counts over all 20 parents even when drawing only five children.

![Systematic reference and four alternatives on the same training video](data/resampling.png)

We compared [five settings](data/resampling.csv) on the same 300 clips. The score averages six absolute discrepancies from the simulator. We divide vertical and horizontal speed errors by the corresponding mean simulator speeds and crossing errors by the simulator’s mean crossing count. Visibility, reversals at both walls and same-side returns use differences in proportions. We detect a reversal from a visible peak or trough in the outer 15% of the frame with at least 4% prominence. The intervals reflect uncertainty across clips for these fitted models. One fit per method cannot establish which rule performs best across training seeds.

## Training losses

![Training losses versus elapsed time on the left and differences from Keras at matched steps on the right](data/losses.png)

Each point averages about 2,000 updates. We interpolate elapsed seconds between logged times. The left panels use a logarithmic time axis. The right panels subtract the Keras loss over the same steps.

Similar losses can hide different motion. On 300 test clips, the agent reappeared on the same side in 49.9% of clear gaps for mixed BF16 and 48.4% for Keras, versus 0% for the simulator. We counted gaps of at least four frames with three consecutive detections immediately before and after each gap.

## Monte Carlo variability

`./run mc` fits the same model ten times with particle seeds 10000–10009. We enable deterministic PyTorch operations. Each fit uses the same initial Keras weights and training video. The seed controls the initial particle states, Gaussian proposal draws and systematic resampling. The example video uses seed 10002. Each dot in the boxplots represents a complete fit.

Relative ESS is averaged over the last 2,000 training updates. We measure motion on 300 fixed test clips, with five matched draws per clip and 87 autonomous frames after 61 observations. Visibility is the fraction of frames with at least three detected pixels outside the mask. Vertical speed is the mean absolute change in visible height in pixels per frame. Crossings count stable returns on the opposite side per draw. The same-side fraction uses all stable returns as its denominator. Dashed lines use the simulator on the same clips.

For the archived multinomial GIF and scores, the median number of crossings per draw was 0.50 (range 0.33–1.11), compared with 2.05 in the simulator. The median same-side return rate was 52% (range 16–69%).

The larger experiment saves `results/mc-systematic/boxplots.csv`, `results/mc-systematic/boxplots.png` and `results/compare.gif`. Use `./run gif --boxplots` to repeat evaluation from the saved fits.

## Run

From the repository root, `./run torch` uses mixed precision on GPUs with native BF16 support and FP32 otherwise. To recreate the original loss comparison after running TensorFlow, use

```bash
./run torch --resampling multinomial --precision fp32 --output results/fp32
./run torch --resampling multinomial --precision bf16 --output results/multinomial
./run losses --torch results/fp32/model.pt --bf16 results/multinomial/model.pt
```
