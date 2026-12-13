# Hidden Markov models and Sequential Monte-Carlo methods project

Aurélien TARROUX, Émile GUILLAUME, Quentin COMMELIN and Rémy SIAHAAN--GENSOLLEN

This repository contains our work for the *Hidden Markov Models and Sequential Monte-Carlo Methods* course in our third year at ENSAE Paris.

We reproduce the experiment in Section 5.3 of [*Online Variational Sequential Monte Carlo*](https://proceedings.mlr.press/v235/mastrototaro24a.html) by Alessandro Mastrototaro and Jimmy Olsson (2024). We also study a simplified toy model. The experiment uses online variational sequential Monte Carlo (OVSMC) to train a generative model on a video of an agent moving behind an occluder.

1. In our [toy model](toy_model/), a point moves along a line, bounces at the endpoints and disappears inside a tunnel. A particle filter estimates its position while learning the drift and noise levels.

   ![A particle filter tracks the point through a tunnel, then predicts its motion](toy_model/data/tunnel.gif)

   The filter uses the first 61 frames of a new trajectory. From frame 62, the model generates 139 steps without observations or visibility cues. The triangle switches from the filter mean to one sampled trajectory. The boxplots summarize ten independent fits. We average relative ESS over the final 2,000 steps and compute the mean test log score on an 800-point grid using a separate 3,000-step walk.

2. In our [reproduction](paper_reproduction/), the model learns from pixels alone. It observes 61 frames and generates the next 87 in the paper’s evaluation. We run the authors’ TensorFlow/Keras code and implement a faster version in PyTorch. The authors use multinomial resampling. Our PyTorch version defaults to systematic resampling. We describe the [implementation differences and training times](paper_reproduction/REPRODUCTION.md).

   ![Simulator and three PyTorch trajectories with synchronized height plots](paper_reproduction/data/compare.gif)

   This archived multinomial animation starts at frame 41. All three samples share the same hidden state through frame 61. Each then uses independent random draws for 256 frames. The plot tracks the agent’s height whenever it is visible. The dashed line marks the end of conditioning after frame 61. The boxplots isolate Monte Carlo variability across ten fits by varying the training particle seed while keeping the video, initial weights and evaluation draws fixed.

## Run

Install Git and [uv](https://docs.astral.sh/uv/) on x86-64 Linux or WSL2. From the repository root, run

```bash
./run toy_model --gif --boxplots  # Generate the tunnel GIF with five boxplots
./run tf          # Train the TensorFlow/Keras reference on GPU
./run torch       # Train the PyTorch reproduction on GPU
./run torch --resampling multinomial --output results/multinomial  # Authors’ sampling rule
./run gif         # Compare three PyTorch samples with the simulator
./run mc          # Train ten particle seeds and add boxplots to the comparison GIF
./run losses      # Plot training losses against elapsed time
```

The launcher creates separate environments and saves outputs to `results/`. The video experiments use an NVIDIA GPU by default.

[MIT license](LICENSE)
