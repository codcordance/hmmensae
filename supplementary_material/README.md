# Supplementary material

[1. Architecture](#architecture) · [2. Reproduction](#reproduction) · [3. Monte Carlo variability](#monte-carlo-variability) · [4. Reference model](#reference-model) · [5. Linear probes](#linear-probes) · [6. Motion error](#motion-error) · [7. Hyperparameter tuning](#hyperparameter-tuning) · [8. Tuned model](#tuned-model) · [9. Comparison](#comparison) · [10. Reproducibility](#reproducibility)

## Architecture

[Open the full-resolution architecture diagram](ovsmc_gru.png)

![Reference model showing how the encoder, proposal, prior, decoder and GRU interact during conditioning and autonomous generation](ovsmc_gru.png)

During conditioning (C), the proposal uses the observed image and the previous GRU memory to sample the latent state. During generation (G), the prior samples it from the previous memory alone. The encoder then reads the generated image to update the GRU. The diagram labels the latent state zₜ, called xₜ in the code.

## Reproduction

We reproduce the moving-agent experiment in Section 5.3 of [Mastrototaro and Olsson (2024)](https://proceedings.mlr.press/v235/mastrototaro24a.html). Our [PyTorch implementation](../paper_reproduction/REPRODUCTION.md) trains online on 100,000 frames at 32 × 32 pixels using systematic resampling. The three samples share the first 61 observations and the same inferred state. They then evolve independently for 256 frames.

![Simulator and three generated trajectories with height traces and five boxplots](reproduction.gif)

## Monte Carlo variability

Each point represents one of ten training runs. Only the particle seed changes. We fix the training video, initial weights, hyperparameters, test videos and generation draws. The spread measures how Monte Carlo randomness during training affects the fitted model.

| Metric | Measurement | Simulator |
|---|---|---:|
| Relative ESS | Mean effective sample size divided by the particle count over the last 2,000 training updates | — |
| Visibility | Fraction of frames with a detection | 67.59% |
| Vertical speed | Mean absolute change in height between consecutive visible frames | 0.678 px/frame |
| Crossings | Mean number of passages ending on the opposite side per rollout | 2.053 |
| Same-side returns | Fraction of passages ending on the starting side | 0% |

We evaluate five 87-frame rollouts after 61 observations on each of 300 test videos. The [detector](../paper_reproduction/evaluate.py) requires at least three pixels scoring 0.5 or more outside the occluder. Their centroid estimates position. A passage requires three consecutive detections in the top or bottom eight rows, at least four frames with neither band active, then three consecutive detections in one band. A missed detection can mimic an occlusion.

## Reference model

Each panel shows the same 3,200 frames from 160 trajectories, colored by simulator height or direction. We fit t-SNE separately to each representation with perplexity 30. The CNN maps fully occluded frames to a single point. The recurrent state can still distinguish them through past observations.

![Reference model at 100k frames. Height and direction in the CNN, latent sample, GRU memory and full state](tsne_reference.png)

## Linear probes

We freeze 20 reference models at successive checkpoints up to one million frames. At each checkpoint, we fit separate ridge regressions for visible and fully occluded frames. We use 128 videos for fitting, 48 for selecting the penalty and 64 for testing. Height is measured by R² and vertical direction by ROC AUC, where 0.5 indicates chance.

![Median height and direction scores over training for four representations, split by visibility](linear_probes.png)

During full occlusion, the CNN gives the same output for every frame. We read the GRU memory before the current update and pair it with the current latent sample. Direction AUC stays at 0.50 for the encoder, while the median for GRU memory rises from 0.879 at 100k to 0.973 at 900k. The curves smooth checkpoint medians on a logarithmic time axis. We evaluated 100 checkpoints for the encoder, latent sample and GRU memory, and 24 for the full state. The band shows pointwise 95% bootstrap intervals for the GRU median.

## Motion error

We designed this score to compare generated motion with the simulator. It gives equal weight to six components. Lower is better. A score of 0.42 does not mean that 42% of frames are wrong.

| Component | Absolute difference | Divisor |
|---|---|---|
| Vertical speed | Mean of per-video differences in vertical speed | Mean simulator vertical speed |
| Horizontal speed | Mean of per-video differences in horizontal speed | Mean simulator horizontal speed |
| Turns | Difference in fractions of rollouts with a reversal near both walls | 1 |
| Crossings | Difference in mean crossings per rollout | Mean simulator crossings |
| Same-side returns | Difference in same-side return fractions | 1 |
| Visibility | Difference in visible-frame fractions | 1 |

We average absolute speed differences over videos with measurable speed. For the other components, we take the absolute difference after aggregation. ESS measures particle degeneracy and stays separate.

## Hyperparameter tuning

At 100,000 frames, we varied one setting at a time across eight seeds. Each bar shows the mean change in motion error from a matched reference. Whiskers show unadjusted 95% confidence intervals for paired differences. GRU width and latent dimension tests use PyTorch initialization. The others use imported Keras weights.

![Hyperparameter comparisons and mean motion error over one million training frames. The strip beneath the curve compares each checkpoint with 100k frames.](hyperparameter_tuning.png)

The curve tracks the default configuration across 20 seeds, with a pointwise 95% bootstrap interval. Each segment of the strip compares one checkpoint with 100k frames. Black marks significantly lower error, hatching marks significantly higher error and grey indicates an inconclusive difference. We applied Holm’s correction to two-sided paired t-tests separately for the 105 settings and the 99 checkpoint comparisons.

## Tuned model

We kept systematic resampling and trained the GRU with the proposal in both models. The tuned configuration combines several changes. The individual tests above do not establish that each change improves performance.

| Setting | Reference | Tuned |
|---|---:|---:|
| Training frames | 100,000 | 900,000 |
| Model particles N | 20 | 5 |
| Proposal draws L | 5 | 6 |
| Recurrent history W | 40 | 80 |
| Latent dimension D | 128 | 256 |
| GRU width H | 32 | 128 |
| Initial weights | Imported from Keras | Initialized in PyTorch |
| Adam learning rate | Fixed at 10⁻⁴ | 50k warmup to 10⁻⁴, then cosine decay |

We planned the learning rate schedule for one million frames. Among 18 checkpoints spaced 50,000 frames apart, 900k had the lowest mean validation error across four seeds.

![Tuned model at 900k frames. The same examples and color scales as the reference model](tsne_tuned.png)

The upward and downward phases separate more clearly in the GRU memory and full state. The two models differ in both training duration and configuration, so these maps alone cannot identify the cause.

## Comparison

The two models observe the same 61 frames before generating 256 frames on their own. The height traces show when the agent reappears and which side it reaches.

![Simulator, reference model at 100k and tuned model at 900k with synchronized height traces](reference_vs_tuned.gif)

## Reproducibility

The [experiment code](code/) runs on Linux x86-64 with uv. The [records](code/records/) include the two sets of model weights as NumPy arrays, the original reference draw, t-SNE coordinates, per-seed scores and validation results. The validation table identifies the GRU update group with `q` for the proposal and `p` for the generative model.

### Render the figures on CPU

From the repository root, run

```bash
cd supplementary_material/code
./run check.py
./render
```

The figures and comparison GIF appear in `code/results/`. The comparison uses the archived fourth reference draw and generates the tuned trajectory from the saved weights. Use `./render --refit` to fit t-SNE again. We embed distinct feature vectors and map duplicate observations back to their shared coordinates. Numerical differences between library versions can change the layout.

For the architecture diagram, run `tectonic -o results ovsmc_gru.tex` then `pdftoppm -r 450 -png -singlefile results/ovsmc_gru.pdf results/ovsmc_gru` in the same folder. The reproduction GIF is the [main animation](../paper_reproduction/data/compare.gif). To repeat its ten fits and generate its boxplots, run `./run mc` from the repository root.

### Repeat the experiments on CUDA

Run these commands from `supplementary_material/code`. Each training command runs one configuration. The published fits used PyTorch 2.8 on RTX 4090 GPUs. The launcher uses the repository's locked PyTorch environment, so new fits can differ.

```bash
./run train.py                 # List job names without starting training
./run train.py gruq300         # Tuned run illustrated in the comparison
./initialize                   # Export Keras initial weights for seeds 0 to 19
./run train.py reference_00    # Matched baseline for the sweep
./run train.py curve_00        # One million frames, checkpoints every 10k
./run probe.py results/curve_00/s100000.pt
```

[grid.py](code/grid.py) defines the sweep. [metrics.py](code/metrics.py) computes the six motion errors. The prior-only comparison reuses each reference fit. The four tuned runs are `gruq300` through `gruq303`. The two illustrations use reference particle seed 10002 from the main reproduction and tuned seed 300.

After all eight-seed sweeps and 20 training curves finish, run `./run aggregate.py` and `./run tuning.py --fresh`. To refit the probes from the 2,000 curve checkpoints, run `./run probe_series.py` then `./run plot_probes.py --fresh`. These commands write under `results/` and leave the published records intact.
