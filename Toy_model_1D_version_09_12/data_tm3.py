"""Données du modèle jouet : un point sur [0,1] qui rebondit aux bornes et traverse un tunnel.

Au lieu de suivre la position et la direction, on suit une variable
latente u qui avance toujours dans le même sens (comme une marche aléatoire avec une dérive v), et la
position réelle est définie comme :
    p = intervalize(u) = 1 - |(u mod 2) - 1|
  si u est dans [0,1] -> le point va vers la droite (p = u)
  si u est dans [1,2] -> le point revient vers la gauche (p = 2 - u)
Le rebond est donc automatique et la direction est implicite dans u.

Modèle :  u_{t+1} = u_t + v + sig_u * eps          (v = vitesse et epsilon~N(0,1))
          y_t     = intervalize(u_t) + sig_y * eta   si le point est hors du tunnel (eta~(0,1))
          y_t     = (rien, masque = 0)              si le point est dans le tunnel
"""
import numpy as np

TUNNEL = (0.35, 0.65)


def intervalize(u):
    return 1.0 - np.abs(np.mod(u, 2.0) - 1.0)


def generate(T=20000, v=0.03, sig_u=0.02, sig_y=0.015, tunnel=TUNNEL, seed=0):
    rng = np.random.default_rng(seed)
    inc = v + sig_u * rng.standard_normal(T)
    inc[0] = 0.0
    u = rng.uniform(0.0, 2.0) + np.cumsum(inc)
    p = intervalize(u)
    mask = ~((p > tunnel[0]) & (p < tunnel[1]))           # True = observé
    y = np.where(mask, p + sig_y * rng.standard_normal(T), 0.0)
    return dict(u=u, p=p, y=y.astype(np.float32), mask=mask.astype(np.float32))


