"""Section 5.3 Keras weight layout and Adam convention."""

import torch
from torch import nn

SCHEDULE = None
DURATION = 99998


def multiplier(t, schedule):
    if schedule == "linear":
        return 1 - 0.99 * t
    if schedule == "exp":
        return 0.01**t
    if schedule == "cosine":
        return 0.01 + 0.495 * (1 + torch.cos(torch.pi * t))
    if schedule == "warmcos":
        return torch.where(
            t < 0.05, 0.01 + 19.8 * t, multiplier((t - 0.05) / 0.95, "cosine")
        )
    raise ValueError(schedule)


@torch.no_grad()
def import_weights(nets, archive):
    def get(key):
        return torch.as_tensor(archive[key])

    def assign(layer, name):
        w = get(name + ".0")
        if isinstance(layer, nn.BatchNorm2d):
            layer.running_mean.copy_(get(name + ".2"))
            layer.running_var.copy_(get(name + ".3"))
        elif isinstance(layer, nn.Linear):
            w = w.T
        else:
            w = w.permute(3, 2, 0, 1)
        layer.weight.copy_(w)
        layer.bias.copy_(get(name + ".1"))

    for net, name, start in (("encodeur", "phi_y", 0), ("decodeur", "mu_y", 1)):
        modules = (
            m
            for m in nets[net]
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d))
        )
        for i, layer in enumerate(modules, start):
            assign(layer, f"{name}.{i}")
    for net, name in (
        ("transition_commune", "mu_x.0"),
        ("transition_mu", "mu_x.1"),
        ("transition_sigma", "sigma_x.1"),
        ("transformation_latente", "phi_x.0"),
        ("proposition1", "mu_prop.0"),
        ("proposition2", "mu_prop.1"),
        ("proposition_mu", "mu_prop.2"),
        ("proposition_sigma", "sigma_prop.2"),
    ):
        layer = nets[net]
        assign(layer[0] if isinstance(layer, nn.Sequential) else layer, name)

    def swap(i):
        update, reset, candidate = get(f"gru.2.{i}").chunk(3, -1)
        return torch.cat((reset, update, candidate), -1)

    gru = nets["gru"]
    gru.weight_ih_l0.copy_(swap(0).T)
    gru.weight_hh_l0.copy_(swap(1).T)
    gru.bias_ih_l0.copy_(swap(2)[0])
    gru.bias_hh_l0.copy_(swap(2)[1])


class KerasAdam:
    """Apply a shared gradient twice with the same iteration, as in TF 2.11."""

    def __init__(self, parameters, shared, lr):
        self.params = parameters
        self.lr = lr
        self.iteration = parameters[0].new_zeros(())
        self.m = [torch.zeros_like(p) for p in parameters]
        self.v = [torch.zeros_like(p) for p in parameters]
        self.indices = (
            range(len(parameters)),
            [i for i, p in enumerate(parameters) if id(p) in shared],
        )
        self.one = self.iteration.new_ones(())

    @torch.no_grad()
    def step(self, gradients):
        self.iteration.add_(1)
        rate = self.lr * (1 - 0.999**self.iteration).sqrt() / (1 - 0.9**self.iteration)
        if SCHEDULE:
            rate = rate * multiplier(
                ((self.iteration - 1) / DURATION).clamp(0, 1), SCHEDULE
            )
        for indices in self.indices:
            if not indices:
                continue
            params, grads, m, v = [
                [values[i] for i in indices]
                for values in (self.params, gradients, self.m, self.v)
            ]
            if rate.is_cuda:
                # Undo the fused kernel's step-one bias correction. Keras
                # scales the rate, leaving epsilon inside the uncorrected denominator.
                torch._fused_adam_(
                    params,
                    grads,
                    m,
                    v,
                    [],
                    [self.one] * len(params),
                    lr=rate * (0.1 / 0.001**0.5),
                    beta1=0.9,
                    beta2=0.999,
                    eps=1e-7 / 0.001**0.5,
                    weight_decay=0.0,
                    amsgrad=False,
                    maximize=False,
                )
            else:
                for p, g, a, b in zip(params, grads, m, v, strict=True):
                    a.add_((g - a) * 0.1)
                    b.add_((g.square() - b) * 0.001)
                    p.sub_(rate * a / (b.sqrt() + 1e-7))

    def state_dict(self):
        return {"m": self.m, "v": self.v, "iteration": self.iteration}

    def load_state_dict(self, state):
        for key in ("m", "v"):
            for dst, src in zip(getattr(self, key), state[key], strict=True):
                dst.copy_(src)
        self.iteration.copy_(state["iteration"])
