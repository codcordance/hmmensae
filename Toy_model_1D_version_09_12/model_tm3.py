"""State Space Model

theta (modèle)    : dictionnaire de 3 tenseurs
                    v (vitesse), log_sig_u (bruit de processus), log_sig_y (bruit d'observation)
lambda (proposal) : petit réseau de neurones 'net' qui corrige le prior
"""
import math
import torch
import torch.nn as nn
from torch.distributions import Normal
import torch.nn.functional as F 
torch.set_default_dtype(torch.float64)

from data_tm1 import TUNNEL

def position_interval(u):
    return 1.0 - torch.abs(torch.remainder(u, 2.0) - 1.0)  # torch.remainder calcule le modulo



def init_model(v0=0.01, sig_u0=0.05, sig_y0=0.05, hid=16):
    """Crée theta (dictionnaire contenant ses 3 coordonnées) et le proposal lambda : deux petits réseaux (Section 5.1)."""
    theta = {"v": torch.tensor(float(v0), requires_grad=True),
             "log_sig_u": torch.tensor(math.log(sig_u0), requires_grad=True),
             "log_sig_y": torch.tensor(math.log(sig_y0), requires_grad=True)}
    net = nn.ModuleDict({   # lambda = tous les poids et biais des deux réseaux du proposal 
    #   réseau apprenant "mu"  : avec (x_t, y_{t+1}) renvoie un incrément et il faut ensuite faire mu_lambda  = u_t + sortie
    #   réseau "sigma" : (x_t, y_{t+1}) -> écart-type > 0 (grâce à softplus), on a directement sigma_lambda
    # 4 entrées par réseau en fait (cf features)
        "mu":  nn.Sequential(nn.Linear(4, hid), nn.ReLU(), nn.Linear(hid, 1)),
        "sig": nn.Sequential(nn.Linear(4, hid), nn.ReLU(), nn.Linear(hid, 1))})
    with torch.no_grad():
        net["mu"][-1].bias.zero_()          # incrément initial proche de 0
        net["sig"][-1].bias.fill_(-3.0)     # softplus(-3) ~ 0.05 , on choisit les valeurs de départ pour ne pas avoir une randomisation qui commence avec des valeurs absurdes par rapport à l'échelle du problème
    return theta, net



def sig_u(theta):
    return torch.exp(theta["log_sig_u"])


def sig_y(theta):
    return torch.exp(theta["log_sig_y"])


def theta_parameters(theta):
    return list(theta.values())


def lambda_parameters(net):
    return list(net.parameters())


# densités du modèle
def log_m(theta, u, x_new):
    return Normal(u + theta["v"], sig_u(theta)).log_prob(x_new)


def log_g(theta, x_new, y, mask):
    return mask * Normal(position_interval(x_new), sig_y(theta)).log_prob(y)   # 0 dans le tunnel

def log_g(theta, x_new, y, mask, eps=5e-3):
    p = position_interval(x_new)
    dist_out = torch.relu(TUNNEL[0] - p) + torch.relu(p - TUNNEL[1])          # distance hors tunnel (si mask=0)
    dist_in = torch.relu(torch.minimum(p - TUNNEL[0], TUNNEL[1] - p))        # distance dans tunnel (si mask=1)
    obs = Normal(p, sig_y(theta)).log_prob(y) - 0.5 * (dist_in / eps) ** 2 # Si la particule p est dans la bonne zone, 
    # dist_in ou dist_out vaut 0 ; si elle est du mauvais côté, 
    # la log densité log_g est pénalisée (ce qui pénalise donc le poids
    # qui lui est attribué g) de 1/2 * (distance / epsilon)^2, epsilon à définir
    hid = -0.5 * (dist_out / eps) ** 2
    return torch.where(mask > 0.5, obs, hid)

# proposal
def features(u, y, mask):
    """Entrées du réseau : (x_t, y_{t+1}) avec u rendu périodique, plus le masque."""
    y_obs = (mask * y) * torch.ones_like(u)
    return torch.stack([torch.cos(math.pi * u), torch.sin(math.pi * u), # On lui donne aussi cos(pi*u) et sin(pi*u) pour qu'il capte la similarité des points à modulo 2 
                        y_obs, mask * torch.ones_like(u)], dim=-1)



def proposal(theta, net, u, y, mask, mode="learned"):
    """si mode "learned": r(. | u_t, y_{t+1}) = N(mu_lambda, sigma_lambda^2) comme dans la Section 5.1 (et pas comme 5.3)
    si mode "bootstrap : r = m (le prior) sans utiliser la nouvelle observation y_{t+1}"""
    if mode == "bootstrap":
        return u + theta["v"], sig_u(theta).expand_as(u)
    x = features(u, y, mask)
    mu = u + net["mu"](x)[:, 0]                       # état précédent + incrément appris
    sig = F.softplus(net["sig"](x)[:, 0]) + 1e-3      # écart-type > 0
    return mu, sig
