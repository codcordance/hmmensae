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

## Native-resolution Torch runs

```bash
./run fp8 --resolution 2048 --score-grid 64 --frames 262144 --seed 10002 \
  --native-horizontal --validate --output results/native-2048
./run fp8 --checkpoint results/native-2048/model.pt --native-horizontal \
  --observed 64 --future 512 --cohort fresh40 --cohort phase40 --output results/native-2048-long
```

The simulator and decoder use a 2,048 × 2,048 pixel lattice. The model uses visible-pixel moments from that lattice. It scores each training image and feeds back its predictions on a 64 × 64 grid, with target brightness averaged over each cell. The native frames are evaluated directly from the spatial decoder's probability field. The scene keeps the fixed occluder and the fitted horizontal random walk from the 32 × 32 recipe. The recurrent model learns the vertical motion.

The first command trains from scratch for three passes over 262,144 distinct frames with 12 lags and evaluates 460 separate clips with 61 observed and 87 autonomous frames per clip. This configuration took 16.68 s to train on an RTX 5050 Laptop GPU. It passed 24 of 24 motion checks, with visible reversals at both walls in 2,264 of 2,300 forecasts.

The second command advances the same checkpoint for 512 steps after 64 observations. All 400 forecasts show visible reversals at both walls. Four of six motion checks pass at this horizon. The two intervals for occluder crossing counts extend beyond the preset margin. See `training.json` for training time and `validation.csv` and `native-audit.json` for the evaluation. [W&B run](https://forge.coreweave.com/wandb/hmmensae/hmmensae/runs/fp8native2048-262144-s10002) · [Video with synchronized height](https://api.forge.coreweave.com/files/hmmensae/images/projects/45572521/learning-to-bounce-fp8-2048-262144-512-with-height.mp4)

With FFmpeg installed, render the saved example alongside the simulator and a synchronized height plot. [Recorded validation data](data/native_validation/)

```bash
uv run --locked --project torch --with pillow python -m ovsmc.render_native \
  results/native-2048-long/holdout-example.npz results/native-2048-long/forecast.mp4 \
  --training-frames 262144
```

## License

[MIT](LICENSE) for this project's code. The launcher fetches the authors' source from its pinned upstream revision.
