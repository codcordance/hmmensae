"""OVSMC (Algorithme 2 de l'article), en fonctions.
Pour chaque observation y_{t+1} :
  1) phase lambda : L particules, un pas de gradient sur le réseau (proposal)
  2) phase theta  : N particules, un pas de gradient sur theta (éq. (6) de l'article)
     puis on garde ces N particules.
Aucune trajectoire n'est stockée : l'état est juste (u^i, log w^i), i = 1..N.
"""
import math
import torch
from torch.distributions import Normal
from model_tm1 import log_m, log_g, proposal, theta_parameters, lambda_parameters


def init_optimizers(theta, net, lr_theta=1e-3, lr_lambda=1e-3):
    r"""En théorie, dans l'algo 2, la mise à jour de theta_{t+1} se fait par montée de gradient stochastique selon la formule $$\theta_{t+1} = \theta_t + \gamma_{t+1}^\theta \cdot g_t \quad \text{où } g_t = \nabla_\theta \log \Omega_{t+1}$$.
    Mais au début de la section 5 du papier, ils disent qu'en pratique "Stochastic gradients are passed to the ADAM optimizer", c'est donc ce que l'on fait ici.
    Ce que fait Adam: Il reçoit le gradient brut $g_t$ calculé par .backward(). Il maintient deux moyennes mobiles pour chaque paramètre (v, log_sig_u, log_sig_y (***)) :$\hat{m}_t$ : la moyenne lissée des derniers gradients (pour éviter de zigzaguer à cause du bruit des particules).$\hat{v}_t$ : la moyenne lissée des gradients au carré (qui mesure l'ordre de grandeur typique du gradient de chaque paramètre).Il met à jour $\theta$ avec la formule :$$\theta_{t+1} = \theta_t - \gamma_t \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
    Où gamma_t a été définie à l'itération précédente (ici comme 1/sqrt(t+1))
    (***) Pourquoi sur les trois paramètres: car Adam retient les deux moyennes mobiles pour chaque coordonnées du gradient, i.e une dérivée partielle en fonction de chaque paramètre de theta =(v,sigma_u,sigma_y)  ($$g_t = \nabla_\theta \log \Omega_t = \begin{pmatrix} \frac{\partial \log \Omega_t}{\partial v} \\ \frac{\partial \log \Omega_t}{\partial \log \sigma_u} \\ \frac{\partial \log \Omega_t}{\partial \log \sigma_y} \end{pmatrix}$$)
    A SUPPRIMER/REDUIRE AVANT RENDU
    Deux optimiseurs distincts : un pour theta (modèle), un pour lambda (réseau du proposal)."""
    opt_theta = torch.optim.Adam(theta_parameters(theta), lr=lr_theta)  # Mise à jour theta_{t+1} (cf ligne 14 algo 2)
    opt_lambda = torch.optim.Adam(lambda_parameters(net), lr=lr_lambda)  # Mise à jour lambda_{t+1} (cf ligne 7 algo 2)
    return opt_theta, opt_lambda


def decay_lr(opt, lr0, t):
    r"""Pas d'apprentissage gamma_t = lr0 / sqrt(1 + t), comme dans le Corollaire 4.8 (appliqué à theta seulement).
    En fait on, on cherche à maximiser une fonction objectif, l'ELBO de l'article, pour trouver theta optimal.
    On cherche donc à ce que le gradient asymptotique(ment) s'annule (i.e h(theta)=0, c'est le gradient de l'estimateur "particulaire" de la vraisemblance $\nabla_{(\lambda,\theta)} \log \left(\prod_{t=0}^T \frac{1}{N}\Omega_t(\lambda, \theta)\right)$ où omega_t=somme des N poids au temps t), ce qui équivaut à vouloir que E[||h(theta_{tau}||^2] tende vers 0.
    Or, le théorème 4.7 donne l'inégalité (cf p.6) $$\mathbb{E}[\Vert{}h(\theta_\tau)\Vert{}^2] \le \frac{b + b' \sum_{s=0}^t (\gamma_{s+1}^\theta)^2}{\sum_{s=0}^t \gamma_{s+1}^\theta}$$,
    De plus, l'inégalité de Cauchy donne $\sum_{s=1}^t \gamma_s \le \sqrt{t} \sqrt{\sum_{s=1}^t \gamma_s^2}$, la borne ne peut donc pas décroître plus vite que 1/sqrt(t).
    Or il se trouve qu'on atteint un ordre très proche O(log(t)/sqrt(t))  pour gamma= c/sqrt(t) (Corollaire 4.8), on s'en contente et on choisit gammat=1/sqrt(t) comme on peut supposer que c'est suggéré par l'article."""
    # REVOIR AVEC LES AUTRES ET REDUIRE AVANT RENDU
    for g in opt.param_groups:
        g["lr"] = lr0 / math.sqrt(1.0 + t)


def init_particles(N):
    # u_{-1} uniforme sur le cercle [0,2) : loi invariante de la dynamique "enroulée"
    u = 2.0 * torch.rand(N)
    logw = torch.zeros(N)
    return u, logw


def resample(logw, n):  # by "systematic" procedure
    w = torch.softmax(logw, 0)  # transforme les log-poids en probabilités qui somment à 1
    cdf = torch.cumsum(w, 0)  # calcule la fonction de répartition cumulée (C_1, C_2,... C_N), qui découpe l'intervalle [0, 1] en $N$ segments de longueurs W^i
    cdf[-1] = 1.0  # sécurité numérique (évite que la somme soit 0.9999999)
    points = (torch.arange(n, dtype=w.dtype) + torch.rand(1)) / n  # u_k= (k + U[0,1])/n , k=1,..,n-1
    return torch.searchsorted(cdf, points)  # pour chaque point u_k, trouve l'indice j du segment dans lequel il tombe (C_{j-1} < u_k < C_j)


def log_weights(theta, net, u, idx, y, mask, mode="learned"):
    """log w = log m + log g - log r avec x_new = mu + sigma * eps (reparamétrisation)."""
    u = u[idx]                                    # particules ré-échantillonnées
    mu, sig = proposal(theta, net, u, y, mask, mode)
    x_new = mu + sig * torch.randn_like(mu)
    log_r = Normal(mu, sig).log_prob(x_new)
    return log_m(theta, u, x_new) + log_g(theta, x_new, y, mask) - log_r, x_new


def step(u, logw, y, mask, theta, net, opt_theta, opt_lambda,
         L=5, mode="learned", learn=True):
    """Traite une observation y_{t+1}.
    Retourne (nouvelles particules u, nouveaux log-poids, estimation de log p(y_{t+1} | y_{0:t}), ESS normalisé)."""
    N = len(u)
    if learn:
        if mode == "learned":
            # 1) phase lambda : L particules (petit L), un pas sur le réseau
            lw_L, _ = log_weights(theta, net, u, resample(logw, L), y, mask, mode)
            opt_theta.zero_grad(); opt_lambda.zero_grad()   # on remet les DEUX à zéro : backward() remplit tous les gradients
            (-torch.logsumexp(lw_L, 0)).backward()
            opt_lambda.step()
        # 2) phase theta : N particules, un pas sur theta (avec le proposal déjà mis à jour)
        lw, x_new = log_weights(theta, net, u, resample(logw, N), y, mask, mode)
        opt_theta.zero_grad(); opt_lambda.zero_grad()
        (-torch.logsumexp(lw, 0)).backward()
        opt_theta.step()
    else:   # évaluation: aucun apprentissage
        with torch.no_grad():
            lw, x_new = log_weights(theta, net, u, resample(logw, N), y, mask, mode)

    lw, x_new = lw.detach(), x_new.detach()
    u_next = torch.remainder(x_new, 2.0)   # exact : m ne dépend que de l'incrément, g est 2-périodique
    ll = (torch.logsumexp(lw, 0) - math.log(N)).item()
    ess = (1.0 / (torch.softmax(lw, 0) ** 2).sum() / N).item()
    return u_next, lw, ll, ess
