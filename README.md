# Hidden Markov models and Sequential Monte-Carlo methods project

Aurélien TARROUX, Émile GUILLAUME, Quentin COMMELIN and Rémy SIAHAAN--GENSOLLEN

What can we infer about a moving object once it disappears from view? We explore this question with online variational sequential Monte Carlo (OVSMC).

- In the [1D toy model](toy_model/), a point passes through a tunnel. A particle filter tracks its position and learns the drift and noise levels from noisy observations.
- In our [reproduction of Section 5.3](paper_reproduction/REPRODUCTION.md), a recurrent model learns from pixels alone. It observes 61 frames and generates the next 87.

![The simulator and one trajectory each from TensorFlow and PyTorch](paper_reproduction/data/compare.gif)

The gray strip hides the agent. The animation starts at frame 41. After the tick, the models generate their own continuations without seeing any more frames from the simulator.

## Run

Install Git and [uv](https://docs.astral.sh/uv/) on x86-64 Linux or WSL2. Run these commands from the repository root.

```bash
./run toy_model   # Train and test the 1D filter on CPU
./run tf          # Train the TensorFlow/Keras reference on GPU
./run torch       # Train the PyTorch reproduction on GPU
./run gif         # Compare both models on the same clip
```

The launcher creates a separate locked environment for each model. The video experiments use an NVIDIA GPU by default. See [training times and CPU checks](paper_reproduction/REPRODUCTION.md).

Outputs include `results/toy_model/filter.png` and `results/compare.gif`.

[MIT license](LICENSE)
