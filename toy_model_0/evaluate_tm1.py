"""Évaluation : on répète l'apprentissage avec plusieurs graines (données ET particules
différentes) et on trace des boxplots des paramètres appris, avec les vraies valeurs en rouge."""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
 
from data_tm1 import generate
from model_tm1 import init_model, sig_u, sig_y
from ovsmc_tm1 import init_optimizers, decay_lr, init_particles, step
 
# vraies valeurs : à garder identiques à celles de train.py
V_TRUE, SIG_U_TRUE, SIG_Y_TRUE = 0.03, 0.02, 0.015
T, N, L = 30000, 1000, 5
LR_THETA, LR_LAMBDA = 10e-3, 1e-3
MODE = "learned"        # "bootstrap" = sans apprendre lambda (plus rapide)
N_SEEDS = 5
 
 
def train_once(seed):
    """Un apprentissage complet. Retourne (|v|, sig_u, sig_y, ESS moyen des 2000 derniers pas)."""
    torch.manual_seed(seed)
    data = generate(T, V_TRUE, SIG_U_TRUE, SIG_Y_TRUE, seed=seed)       # données différentes par graine
    ys, ms = torch.from_numpy(data["y"]), torch.from_numpy(data["mask"])
    theta, net = init_model(v0=0.01, sig_u0=0.05, sig_y0=0.05)          # départ volontairement faux
    opt_theta, opt_lambda = init_optimizers(theta, net, LR_THETA, LR_LAMBDA)
    u, logw = init_particles(N)
    ess = []
    for t in range(T):
        decay_lr(opt_theta, LR_THETA, t)
        u, logw, _, e = step(u, logw, ys[t], ms[t], theta, net, opt_theta, opt_lambda,
                             L=L, mode=MODE)
        ess.append(e)
    return abs(theta["v"].item()), sig_u(theta).item(), sig_y(theta).item(), np.mean(ess[-2000:])
 
 
print(f"CONFIG : T={T} N={N} L={L} mode={MODE} lr_theta={LR_THETA} lr_lambda={LR_LAMBDA} "
      f"seeds={N_SEEDS} vrai theta=({V_TRUE}, {SIG_U_TRUE}, {SIG_Y_TRUE})")
res = []
for seed in range(N_SEEDS):
    res.append(train_once(seed))
    print(f"Seed {seed:2d} | |v|={res[-1][0]:.4f}  sig_u={res[-1][1]:.4f}  "
          f"sig_y={res[-1][2]:.4f}  ESS={res[-1][3]:.2f}")
res = np.array(res)                                  # forme (N_SEEDS, 4)
 
fig, ax = plt.subplots(1, 4, figsize=(12, 4))
specs = [("|v|", V_TRUE), ("sig_u", SIG_U_TRUE), ("sig_y", SIG_Y_TRUE), ("ESS", None)]
for j, (axi, (name, true)) in enumerate(zip(ax, specs)):
    axi.boxplot(res[:, j], widths=0.4)
    if true is not None:
        axi.axhline(true, ls="--", c="r", label="Vraie valeur")
        axi.legend(fontsize=8)
    axi.set_title(name)
    axi.set_xticks([])
plt.suptitle(f"OVSMC ({MODE}) sur {N_SEEDS} graines (T={T}, N={N})")
plt.tight_layout()
fname = f"boxplots_N{N}_T{T}_{MODE}.png"            # nom différent selon la config : rien n'est écrasé
plt.savefig(fname, dpi=120)
print("Save :", fname)
 