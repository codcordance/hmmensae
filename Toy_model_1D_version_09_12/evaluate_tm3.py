"""Évaluation : répète l'apprentissage sur N_SEEDS graines et trace les boxplots
des paramètres appris, de l'ESS et de la log-vraisemblance exacte sur test."""
import math
import numpy as np
import torch
from torch.distributions import Normal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_tm1 import generate
from model_tm1 import init_model, sig_u, sig_y, log_g
from ovsmc_tm1 import init_optimizers, decay_lr, init_particles, step

# Vraies valeurs 
V_TRUE, SIG_U_TRUE, SIG_Y_TRUE = 0.03, 0.02, 0.015
T, N, L = 30000, 1000, 5
LR_THETA, LR_LAMBDA = 10e-3, 1e-3
MODE = "learned"        # ou "bootstrap"
N_SEEDS = 10


def train_once(seed):
    """Un apprentissage complet. Retourne (|v|, sig_u, sig_y, ESS moyen des 2000 derniers pas)."""
    torch.manual_seed(seed)
    data = generate(T, V_TRUE, SIG_U_TRUE, SIG_Y_TRUE, seed=seed)
    ys, ms = torch.from_numpy(data["y"]), torch.from_numpy(data["mask"])
    theta, net = init_model(v0=0.01, sig_u0=0.05, sig_y0=0.05)
    opt_theta, opt_lambda = init_optimizers(theta, net, LR_THETA, LR_LAMBDA)
    u, logw = init_particles(N)
    ess = []
    for t in range(T):
        decay_lr(opt_theta, LR_THETA, t)
        u, logw, _, e = step(u, logw, ys[t], ms[t], theta, net, opt_theta, opt_lambda,
                             L=L, mode=MODE)
        ess.append(e)
    return abs(theta["v"].item()), sig_u(theta).item(), sig_y(theta).item(), np.mean(ess[-2000:])


def grid_log_likelihood(data, v, su, sy, size=800):
    """Log-vraisemblance moyenne par pas exacte sur grille périodique [0, 2[."""
    g = torch.linspace(0.0, 2.0, size + 1, dtype=torch.float64)[:-1]
    dx = 2.0 / size
    k = torch.arange(-2, 3, dtype=torch.float64)[None, None, :]
    diff = g[None, :, None] - g[:, None, None] - float(v) - 2.0 * k
    logP = torch.logsumexp(Normal(0.0, float(su)).log_prob(diff) + math.log(dx), dim=2)
    theta_tmp = {
        "v": torch.tensor(float(v), dtype=torch.float64),
        "log_sig_u": torch.tensor(math.log(float(su)), dtype=torch.float64),
        "log_sig_y": torch.tensor(math.log(float(sy)), dtype=torch.float64),
    }
    loga = torch.full((size,), -math.log(size), dtype=torch.float64)
    lls = []
    for y, m in zip(data["y"], data["mask"]):
        pred = torch.logsumexp(loga[:, None] + logP, dim=0)
        lw = pred + log_g(theta_tmp, g, torch.tensor(float(y), dtype=torch.float64),
                          torch.tensor(float(m), dtype=torch.float64))
        ll_t = torch.logsumexp(lw, dim=0)
        lls.append(ll_t.item())
        loga = lw - ll_t
    return float(np.mean(lls))


print(f"CONFIG : T={T} N={N} L={L} mode={MODE} lr_theta={LR_THETA} lr_lambda={LR_LAMBDA} "
      f"seeds={N_SEEDS} vrai theta=({V_TRUE}, {SIG_U_TRUE}, {SIG_Y_TRUE})")

# Entraînements sur N_SEEDS graines
res = []
for seed in range(N_SEEDS):
    res.append(train_once(seed))
    print(f"Seed {seed:2d} | |v|={res[-1][0]:.4f}  sig_u={res[-1][1]:.4f}  "
          f"sig_y={res[-1][2]:.4f}  ESS={res[-1][3]:.2f}")
res = np.array(res)

# Évaluation de la log-vraisemblance exacte sur un flux de test indépendant
test_data = generate(3000, V_TRUE, SIG_U_TRUE, SIG_Y_TRUE, seed=999)
ll_true = grid_log_likelihood(test_data, V_TRUE, SIG_U_TRUE, SIG_Y_TRUE)
ll_ovsmc = np.array([grid_log_likelihood(test_data, r[0], r[1], r[2]) for r in res])
print(f"\nLog-vraisemblance test (grille) : Vrai theta = {ll_true:.4f} | "
      f"OVSMC = {ll_ovsmc.mean():.4f} +/- {ll_ovsmc.std():.4f}")

# Tracé de 5 boxplots (4 métriques d'entraînement + log-vraisemblance test)
all_cols = np.column_stack([res, ll_ovsmc])
specs = [
    ("|v|", V_TRUE),
    ("sig_u", SIG_U_TRUE),
    ("sig_y", SIG_Y_TRUE),
    ("ESS", None),
    ("Log-vrais. (test)", ll_true),
]

fig, ax = plt.subplots(1, 5, figsize=(15, 4))
for j, (axi, (name, true)) in enumerate(zip(ax, specs)):
    axi.boxplot(all_cols[:, j], widths=0.4)
    if true is not None:
        axi.axhline(true, ls="--", c="r", label="Vraie valeur")
        axi.legend(fontsize=8)
    axi.set_title(name)
    axi.set_xticks([])

plt.suptitle(f"OVSMC ({MODE}) sur {N_SEEDS} graines (T={T}, N={N})")
plt.tight_layout()
fname = f"boxplots_N{N}_T{T}_{MODE}.png"
plt.savefig(fname, dpi=120)
print("Save :", fname)