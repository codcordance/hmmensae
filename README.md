# Hidden Markov models and Sequential Monte-Carlo methods project

Aurélien TARROUX, Émile GUILLAUME, Quentin COMMELIN and Rémy SIAHAAN--GENSOLLEN

This repository contains our work for the *Hidden Markov Models and Sequential Monte-Carlo Methods* course in our third year at ENSAE Paris.

We reproduce the experiment in Section 5.3 of [*Online Variational Sequential Monte Carlo*](https://proceedings.mlr.press/v235/mastrototaro24a.html) by Alessandro Mastrototaro and Jimmy Olsson (2024). We also study a simplified toy model. The experiment uses online variational sequential Monte Carlo (OVSMC) to train a generative model on a video of an agent moving behind an occluder.

- In our [toy model](toy_model/), a point moves along a line, bounces at the endpoints and disappears inside a tunnel. A particle filter estimates its position while learning the drift and noise levels.
- In our [reproduction](paper_reproduction/), the model learns from pixels alone. It observes 61 frames and generates the next 87. We run the authors’ TensorFlow/Keras code and implement a faster version in PyTorch. We describe the [implementation differences and training times](paper_reproduction/REPRODUCTION.md).

![The simulator and one generated trajectory each from TensorFlow and PyTorch](paper_reproduction/data/compare.gif)

The animation starts at frame 41. The gray strip hides the agent. The tick marks the start of autonomous generation.

## Run

Install Git and [uv](https://docs.astral.sh/uv/) on x86-64 Linux or WSL2. From the repository root, run

```bash
./run toy_model   # Train and test the 1D filter on CPU
./run tf          # Train the TensorFlow/Keras reference on GPU
./run torch       # Train the PyTorch reproduction on GPU
./run gif         # Compare both models on the same clip
```

The launcher creates separate environments and saves outputs to `results/`. The video experiments use an NVIDIA GPU by default.

[MIT license](LICENSE)
