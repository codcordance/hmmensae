# Hidden Markov models and Sequential Monte-Carlo methods project

Aurélien TARROUX, Émile GUILLAUME, Quentin COMMELIN and Rémy SIAHAAN--GENSOLLEN

How can a model track an object it can no longer see? We study online variational sequential Monte Carlo (OVSMC) in two settings.

- In the [1D toy model](toy/), a point moves through a tunnel. A particle filter estimates its position while learning the drift and noise levels.
- In our [reproduction of Section 5.3](https://proceedings.mlr.press/v235/mastrototaro24a.html), a recurrent model learns from pixels alone. After 61 observed frames, it generates the next 87 without seeing the simulator again.

![The simulator and one generated trajectory from each model. The vertical tick marks the end of conditioning.](data/compare.gif)

The gray strip hides the agent. The animation starts at frame 41. After the tick, each model generates one possible continuation. [Implementation and training times](REPRODUCTION.md)

## Run

On Linux or WSL2, install [uv](https://docs.astral.sh/uv/) and Git. The toy model runs on CPU. The video experiments use an NVIDIA GPU by default.

```bash
./run toy          # Train and test the 1D filter
./run tensorflow   # Train the Keras reference
./run torch        # Train the PyTorch reproduction
./run gif          # Compare the two trained models
```

The launcher installs locked dependencies and writes outputs to `results/`. See `results/toy/filter.png` and `results/compare.gif`.

[MIT license](LICENSE)
