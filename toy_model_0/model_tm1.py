"""SSM 1D explicite + proposal appris, en fonctions (pas de classe).

theta (modèle)    : dictionnaire de 3 tenseurs
                    v (vitesse), log_sig_u (bruit de processus), log_sig_y (bruit d'observation)
lambda (proposal) : petit réseau de neurones `net` qui corrige le prior
"""
import math
import torch
import torch.nn as nn
from torch.distributions import Normal


def position_interval(u):
    return 1.0 - torch.abs(torch.remainder(u, 2.0) - 1.0)  # torch.remainder computes the modulo


def init_model(v0=0.01, sig_u0=0.05, sig_y0=0.05, hid=32):
    """Crée theta (dictionnaire) et le réseau lambda. Retourne (theta, net)."""
    # --- theta (requires_grad=True : PyTorch pourra dériver par rapport à eux)
    theta = {"v": torch.tensor(float(v0), requires_grad=True),
             "log_sig_u": torch.tensor(math.log(sig_u0), requires_grad=True),
             "log_sig_y": torch.tensor(math.log(sig_y0), requires_grad=True)}
    # --- lambda : 6 entrées (voir features) -> 2 sorties (correction de la moyenne, log-échelle de l'écart-type)
    net = nn.Sequential(nn.Linear(6, hid), nn.ReLU(),
                        nn.Linear(hid, hid), nn.ReLU(),
                        nn.Linear(hid, 2))
    with torch.no_grad():                    # sortie ~0 au départ => proposal ~ prior (bootstrap)
        net[-1].weight.mul_(0.1)
        net[-1].bias.zero_()
    return theta, net


def sig_u(theta):
    return torch.exp(theta["log_sig_u"])


def sig_y(theta):
    return torch.exp(theta["log_sig_y"])


def theta_parameters(theta):
    return list(theta.values())


def lambda_parameters(net):
    return list(net.parameters())


# --- densités du modèle
def log_m(theta, u, x_new):
    return Normal(u + theta["v"], sig_u(theta)).log_prob(x_new)


def log_g(theta, x_new, y, mask):
    return mask * Normal(position_interval(x_new), sig_y(theta)).log_prob(y)   # 0 dans le tunnel


# --- proposal
def features(u, y, mask):
    """Les 6 nombres donnés au réseau, pour chaque particule."""
    p_prev = position_interval(u)
    d = 1.0 - 2.0 * (torch.remainder(u, 2.0) >= 1.0).float()   # +1 aller, -1 retour
    innov = mask * d * (y - p_prev)          # "innovation" convertie en espace u
    return torch.stack([torch.cos(math.pi * u), torch.sin(math.pi * u), p_prev, d,
                        mask * torch.ones_like(u), innov], dim=-1)


def proposal(theta, net, u, y, mask, mode="learned"):
    """Retourne (moyenne, écart-type) de r(. | u_t, y_{t+1}).
    mode="learned" : proposal gaussien dont la moyenne et l'écart-type viennent du réseau
    mode="bootstrap" : r = m (le prior), sans utiliser y_{t+1}."""
    if mode == "bootstrap":                  # r = m : proposal = prior
        return u + theta["v"], sig_u(theta).expand_as(u)
    out = net(features(u, y, mask))
    mu = u + theta["v"].detach() + out[:, 0]                          # prior + correction
    sig = sig_u(theta).detach() * torch.exp(torch.clamp(out[:, 1], -5.0, 2.0))
    return mu, sig
