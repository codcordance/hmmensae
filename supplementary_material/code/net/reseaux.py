"""Couches Torch de l’architecture convolutionnelle de la section 5.3."""

import torch
from torch import nn


def glorot(couche):
    nn.init.xavier_uniform_(couche.weight)
    if couche.bias is not None:
        nn.init.zeros_(couche.bias)
    return couche


def dense(entree, sortie, activation=None):
    couche = glorot(nn.Linear(entree, sortie))
    return couche if activation is None else nn.Sequential(couche, activation)


def convolution(entree, sortie, pas, remplissage):
    return glorot(nn.Conv2d(entree, sortie, 4, stride=pas, padding=remplissage))


def deconvolution(entree, sortie, pas, remplissage):
    return glorot(
        nn.ConvTranspose2d(entree, sortie, 4, stride=pas, padding=remplissage)
    )


def encodeur_convolutionnel(filtres=(32, 64, 128, 32)):
    couches = []
    entree = 1
    for sortie in filtres[:-1]:
        couches.extend(
            (
                convolution(entree, sortie, 2, 1),
                nn.LeakyReLU(0.2),
                nn.BatchNorm2d(sortie, eps=1e-3),
            )
        )
        entree = sortie
    couches.extend((convolution(entree, filtres[-1], 1, 0), nn.Flatten()))
    return nn.Sequential(*couches).to(memory_format=torch.channels_last).eval()


def decodeur_convolutionnel(dimension_latente, dimension_memoire):
    entree = dimension_latente + dimension_memoire
    couches = [nn.Unflatten(1, (entree, 1, 1))]
    for sortie, pas, remplissage in ((128, 1, 0), (64, 2, 1), (32, 2, 1)):
        couches.extend(
            (
                deconvolution(entree, sortie, pas, remplissage),
                nn.LeakyReLU(0.2),
                nn.BatchNorm2d(sortie, eps=1e-3),
            )
        )
        entree = sortie
    couches.append(deconvolution(entree, 1, 2, 1))
    return nn.Sequential(*couches).to(memory_format=torch.channels_last).eval()


def memoire_recurrente(dimension_latente, dimension_memoire):
    gru = nn.GRU(dimension_latente + 32, dimension_memoire, batch_first=True)
    nn.init.xavier_uniform_(gru.weight_ih_l0)
    nn.init.orthogonal_(gru.weight_hh_l0)
    nn.init.zeros_(gru.bias_ih_l0)
    nn.init.zeros_(gru.bias_hh_l0)
    return gru


def construire_reseaux(appareil, *, latent=128, memory=32):
    """Instancier l’architecture de la section 5.3 pour un entraînement neuf."""
    x, h = latent, memory
    width = 128
    reseaux = {
        "encodeur": encodeur_convolutionnel(),
        "transition_commune": dense(h, width, nn.ReLU()),
        "transition_mu": dense(width, x),
        "transition_sigma": dense(width, x, nn.Softplus()),
        "proposition1": dense(h + 32, width, nn.ReLU()),
        "proposition2": dense(width, width, nn.ReLU()),
        "proposition_mu": dense(width, x),
        "proposition_sigma": dense(width, x, nn.Softplus()),
        "transformation_latente": dense(x, x, nn.ReLU()),
        "decodeur": decodeur_convolutionnel(x, h),
        "gru": memoire_recurrente(x, h),
    }
    return {nom: reseau.to(appareil) for nom, reseau in reseaux.items()}
