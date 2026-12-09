"""Apprentissage en ligne où on passe une fois sur les T données (theta ET lambda appris)."""
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_tm1 import generate
from model_tm1 import init_model, sig_u, sig_y
from ovsmc_tm1 import init_optimizers, decay_lr, init_particles, step

p = argparse.ArgumentParser()
p.add_argument("--T", type=int, default=30000)
p.add_argument("--N", type=int, default=1000)  # Nombre de particules pour boucle theta
p.add_argument("--L", type=int, default=5)  # nombre de particules pour boucle lambda
p.add_argument("--lr_theta", type=float, default=10e-3)  # Taux d'apprentissage de theta (REVOIR QUELLE VALEUR ADAPTEE)
p.add_argument("--lr_lambda", type=float, default=1e-3)  # Taux d'apprentissage de lambda (constant)
p.add_argument("--mode", choices=["learned", "bootstrap"], default="learned")  # bootstrap = sans apprendre lambda
p.add_argument("--seed", type=int, default=0)
# vraies valeurs (génération des données)
p.add_argument("--v", type=float, default=0.03)
p.add_argument("--sig_u", type=float, default=0.02)
p.add_argument("--sig_y", type=float, default=0.015)
a = p.parse_args()

torch.manual_seed(a.seed)
data = generate(a.T, a.v, a.sig_u, a.sig_y, seed=a.seed)
ys, ms = torch.from_numpy(data["y"]), torch.from_numpy(data["mask"])

theta, net = init_model(v0=0.01, sig_u0=0.05, sig_y0=0.05)      # valeurs initiales volontairement fausses
opt_theta, opt_lambda = init_optimizers(theta, net, lr_theta=a.lr_theta, lr_lambda=a.lr_lambda)
u, logw = init_particles(a.N)

hist = {"v": [], "sig_u": [], "sig_y": []}
lls, ess = [], []  # listes pour enregistrer log-likelihood =ll et ESS
for t in range(a.T):
    decay_lr(opt_theta, a.lr_theta, t)      # gamma_t = lr_theta / sqrt(1 + t)
    u, logw, ll, e = step(u, logw, ys[t], ms[t], theta, net, opt_theta, opt_lambda,
                          L=a.L, mode=a.mode)
    lls.append(ll); ess.append(e)
    hist["v"].append(theta["v"].item()); hist["sig_u"].append(sig_u(theta).item())
    hist["sig_y"].append(sig_y(theta).item())
    if (t + 1) % 2000 == 0:  # juste pour afficher résumé dans la console pour suivre la convergence
        print(f"t={t+1:6d}  v={hist['v'][-1]:.4f}  sig_u={hist['sig_u'][-1]:.4f}  "
              f"sig_y={hist['sig_y'][-1]:.4f}  ll moy={np.mean(lls[-2000:]):7.3f}  "
              f"ESS moy={np.mean(ess[-2000:]):.2f}")

torch.save({"theta": {k: p_.detach() for k, p_ in theta.items()},
            "net": net.state_dict()}, "tunnel_model.pt")
k = 200
fig, ax = plt.subplots(2, 2, figsize=(10, 6))
for axi, (name, true) in zip(ax.ravel()[:3], [("v", a.v), ("sig_u", a.sig_u), ("sig_y", a.sig_y)]):
    axi.plot(hist[name]); axi.axhline(true, ls="--", c="k"); axi.set_title(name)
ax[1, 1].plot(np.convolve(ess, np.ones(k) / k, mode="valid")); ax[1, 1].set_title("ESS normalisé (moy. mobile)")
for axi in ax.ravel(): axi.set_xlabel("t")
plt.tight_layout(); plt.savefig("training_curves_1.png", dpi=120)
print("Save: tunnel_model_1.pt, training_curves_1.png")  # tunnel_model.pt = theta appris + poids du réseau ; training_curves.png = v, sig_u, sig_y et ESS (moyenne mobile sur 200 pas)
