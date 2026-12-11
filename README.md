# Hidden Markov models and Sequential Monte-Carlo methods project

A project by Aurélien TARROUX, Émile GUILLAUME, Quentin COMMELIN and Rémy SIAHAAN--GENSOLLEN. [Version française](README.fr.md)

We reproduce the moving-agent experiment in Section 5.3. After 61 observed frames, the model generates 87 frames in which the agent can disappear behind the occluder and reappear. [Paper](https://proceedings.mlr.press/v235/mastrototaro24a.html) · [Authors' code](https://bitbucket.org/amastrot/ovsmc/)

| Version | Changes | Time on an RTX 5050 Laptop |
| --- | --- | --- |
| Original TensorFlow | Published convolutional VRNN with a 32-unit GRU and a 128-dimensional latent state. | 11 h 37 min 47 s. The run produced NaNs late in training. |
| TensorFlow graph | Same network and 99,999 updates. We trace each update and evaluate the Bernoulli score in logit space at rounded endpoints. | 2 h 17 min 25 s of training, including compilation and recovery. |
| Torch BF16 mix | Spatial decoder, 24-unit GRU, 32-dimensional latent state and ReGLU proposal. | 18.08 s cold · 4.07–5.58 s warm. |
| Torch FP8 mix | Spatial decoder, 32-unit GRU and 32-dimensional latent state. We compile the sigmoid-gated proposal with `torch.compile`. | 14.73–18.43 s cold · 3.57–4.52 s warm. |

Both Torch versions train on about 50,000 frames in parallel segments and fit horizontal diffusion from the training video. Both reproduce the occlusion and reappearance shown in the paper. Their paired 95% intervals fall within our margins for presence, speed and crossings in each of eight validation sets, covering 460 clips. [Validation data](data/reference_validation.csv)

Torch times include training and saving five trajectories. Warm runs reuse an initialized Python and CUDA process and start from fresh weights.

## Run

Use Linux or WSL2 with an NVIDIA GPU, [uv](https://docs.astral.sh/uv/) and a C compiler. The launcher sets up the locked environments on first use and writes to `results/reproduction/`.

```bash
./run bf16 --validate
./run fp8 --validate
./run tensorflow-graph
./run tensorflow-original
```

Omit `--validate` to save the paper trajectories alone. Use `./run tensorflow-graph --steps 43` for a short check.

## Quentin's notebook

[Quentin's Keras notebook](moving_agent_fait_maison.ipynb) and [Torch port](moving_agent_torch.ipynb). The Torch notebook walks through the simulation, convolutional VRNN, 40-lag particle filter and checkpoint recovery. It plots both losses, ESS, reconstructions and visible-pixel error.

```bash
uv run --locked --project torch --group notebook python -m quentin_torch.executer --images 150 --appareil cuda
```

Omit `--images 150` to use all 9,999 notebook frames. Without `--appareil cuda`, the launcher selects CUDA when available. The executed notebook, filter checkpoints and metrics CSV go to `results/quentin/`.

Add `--wandb-project hmmensae` to track losses, ESS, visible-pixel error and effective lags in W&B. Use `--lags 20` to change the history window. Prefix the command with `WANDB_MODE=offline` to keep the log local.

### 100,000-frame run

Create a private `hmmensae` project in W&B Models. Replace `YOUR_ENTITY` with the user or team name from the project URL.

```bash
uv run --locked --project torch --group notebook wandb login --verify
uv run --locked --project torch --group notebook python -m quentin_torch.run_long --entite YOUR_ENTITY --appareil cuda --verifier
uv run --locked --project torch --group notebook python -m quentin_torch.run_long --entite YOUR_ENTITY --appareil cuda
```

The run starts from fresh weights and uses 40 lags. It saves a checkpoint every 1,000 frames in `results/quentin/long-100000-lag40/`. Repeat the same command to resume on the same device and W&B run. Use `--dossier` to start a fresh run.

W&B tracks raw curves, 100- and 1,000-frame rolling means, ESS quantiles and visible-pixel error both when the agent is visible and when it is fully occluded. Each checkpoint adds an image with the observation, the weighted reconstruction, its error and uncertainty, and the three highest-weight particles.

For the high-resolution experiment, add `--appareil cuda --resolution 1024 --compiler-score`. The launcher renders the video in blocks, runs the convolutions in BF16 and scales the pixel score to the 32 × 32 reference area. It keeps weights at frames 1,000, 10,000, 25,000, 50,000 and 100,000 when checkpoint intervals align with those milestones.

On an RTX 5050 Laptop GPU, the 1024-pixel run took 45 min 01 s. The 32-pixel run took 6 min 30 s. Visible-pixel error measures filtered reconstruction after observing the current frame. The validation above covers the autonomous generation experiment in Section 5.3.

### Autonomous pixel forecasts

Train the convolutional VRNN on the released simulator's 32 × 32 images. The validation uses a fresh set of 64 clips. The encoder sees 64 observations, then receives the decoder's own pixel probabilities for 512 steps. The model trains from images alone.

```bash
uv run --locked --project torch --group notebook python -m quentin_torch.run_long \
  --images 100000 --graine-video 0 --bruit .02 --lags 40 --appareil cuda \
  --hors-ligne --dossier results/image-only-32
uv run --locked --project torch python -m quentin_torch.valider_autonomie results/image-only-32
```

The validation saves image arrays, measured trajectories and JSON metrics. It measures each turn from the foreground pixels near a wall, using nine successive detections. The simulator noise is the standard deviation of 0.02 in the published source code.

To adapt the trained model to native 256 × 256 frames, initialize the subpixel channels from the 32 × 32 weights and train them on round-agent images. The weights at frame 0 provide a comparison before fine-tuning.

```bash
uv run --locked --project torch --group notebook python -m quentin_torch.run_long \
  --images 65536 --arreter-apres 16384 --resolution 256 --disque --diametre .14 \
  --graine-video 17 --bruit .02 --taux-adam .00002 --lags 40 --appareil cuda \
  --initialiser-depuis results/image-only-32/checkpoint.pt --hors-ligne --anglais \
  --checkpoint-toutes 2048 --dossier results/image-only-256
uv run --locked --project torch python -m quentin_torch.valider_autonomie \
  results/image-only-256 --checkpoint 16384
```

### 262,144 frames at 2048 pixels

This run starts from fresh weights and keeps the 40-lag OVSMC training loop. A round disk replaces the cross-shaped agent, with the original motion and occluder. The encoder skips empty tiles and shares the contribution of the fixed occluder. The decoder scores every pixel at 2,048 × 2,048. Convolutions use BF16 and the particle filter uses FP32.

```bash
uv run --locked --project torch --group notebook python -m quentin_torch.run_long \
  --images 262144 --resolution 2048 --disque --appareil cuda --entite YOUR_ENTITY --anglais
```

The resolution comparison starts each model from fresh weights with the same simulator seed, noise and disk diameter. At 2,048 × 2,048, the scaled-rate variant reduces the first encoder convolution's learning rate by a factor of 64 relative to the other layers.

```bash
uv run --locked --project torch --group notebook python -m quentin_torch.run_long \
  --images 262144 --resolution 2048 --disque --diametre .14 --bruit .02 --graine-video 17 \
  --reference-pas-encodeur 256 --lags 40 --appareil cuda --hors-ligne --anglais \
  --checkpoint-toutes 2048 --dossier results/image-only-scratch-2048
uv run --locked --project torch python -m quentin_torch.valider_autonomie \
  results/image-only-scratch-2048 --checkpoint 262144 --batch 8 --test-seed 9917
```

For the feedback diagnostic, add `--feedback observed`. The model predicts the current image from its prior, then uses the actual image to update its memory for the next prediction.

### Controlled bounce experiment

This experiment isolates vertical rebounds with a small round disk. It fits a symmetric transition to foreground centroids measured on 262,144 simulated 1,024 × 1,024 frames and uses the simulator's velocity labels during training. Each held-out clip starts with 64 observed frames, then runs for 512 frames using its own predictions. The FP32 fit recovers 4,366 of 4,367 test rebounds within one frame across 256 clips.

```bash
uv run --locked --project torch --group notebook python -m quentin_torch.bounce
uv run --locked --project torch --group notebook python -m quentin_torch.render_bounce results/quentin/learned-bounce-1024
```

The first command writes the precision benchmark, fitted transition and held-out trajectories. The second uses FFmpeg and DejaVu Sans to render two held-out trajectories next to their reference simulations.

### Supervised state-space experiments

The [motion_ssm experiments](motion_ssm/README.md) use simulated masks, positions and displacements to train a separate moving-disk model. The same directory includes a learned native pixel decoder and a validation script that measures rebounds from decoded images.

## License

[MIT](LICENSE) for this project's code. The launcher fetches the authors' source from its pinned upstream revision.
