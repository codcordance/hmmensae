"""Vidéo rendue à la volée et convolutions à sous-pixels pour les grands formats."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .donnees import positions_video
from .reseaux import convolution, decodeur_convolutionnel, deconvolution, encodeur_convolutionnel


class VideoHauteResolution:
    def __init__(self, nombre, resolution, graine):
        self.resolution = resolution
        facteur = resolution // 32
        positions = np.array(list(positions_video(nombre, graine)))
        centres = facteur * (positions * (31, -31 / 5) + (0.5, 31.5)) - 0.5
        rayons = facteur * np.array(((2.5, 1.5), (1.5, 2.5)))
        self.bornes = np.ceil(centres[:, None, None, :] + np.stack((-rayons, rayons))).astype(np.int16)
        self.min_occulteur = (facteur, 8 * facteur)
        self.max_occulteur = (31 * facteur, 24 * facteur)

    def image(self, indice):
        image = np.zeros((self.resolution, self.resolution), dtype=np.float32)
        minima, maxima = np.clip(self.bornes[indice], 0, self.resolution)
        for (x0, y0), (x1, y1) in zip(minima, maxima, strict=True):
            image[y0:y1, x0:x1] = 1
        x0, y0 = self.min_occulteur
        x1, y1 = self.max_occulteur
        image[y0:y1, x0:x1] = 0.5
        return image

    def pixels_visibles(self, debut, fin):
        minima, maxima = np.clip(self.bornes[debut:fin], 0, self.resolution).astype(np.int32).transpose(1, 0, 2, 3)

        def aire_union(a, b):
            rectangles = np.maximum(b - a, 0).prod(axis=-1).sum(axis=-1)
            intersection = np.maximum(b.min(axis=1) - a.max(axis=1), 0).prod(axis=-1)
            return rectangles - intersection

        return (aire_union(minima, maxima)
                - aire_union(np.maximum(minima, self.min_occulteur), np.minimum(maxima, self.max_occulteur)))


class FenetresRendues:
    def __init__(self, bornes, video, lags, appareil):
        self.bornes = torch.as_tensor(bornes, device=appareil)
        self.taille_bloc = lags + min(128, 32 * (1024 // video.resolution) ** 2)
        self.x = torch.arange(video.resolution, device=appareil).reshape(1, 1, -1)
        self.y = self.x.transpose(1, 2)
        x0, y0 = video.min_occulteur
        x1, y1 = video.max_occulteur
        self.occulteur = (self.x >= x0) & (self.x < x1) & (self.y >= y0) & (self.y < y1)
        self.debut = self.fin = 0

    def __getitem__(self, indices):
        debut, fin, pas = indices.indices(len(self.bornes))
        if pas != 1 or fin <= debut:
            raise ValueError("Le rendu attend une fenêtre contiguë et non vide.")
        if debut < self.debut or fin > self.fin:
            self.debut = debut
            self.fin = min(len(self.bornes), max(fin, debut + self.taille_bloc))
            minima, maxima = self.bornes[self.debut:self.fin].unbind(dim=1)

            def rectangle(i):
                x0, y0 = minima[:, i, :, None, None].unbind(dim=1)
                x1, y1 = maxima[:, i, :, None, None].unbind(dim=1)
                return (self.x >= x0) & (self.x < x1) & (self.y >= y0) & (self.y < y1)

            agent = rectangle(0) | rectangle(1)
            self.cache = torch.where(self.occulteur, 0.5, agent.float()).unsqueeze(1)
        return self.cache[debut - self.debut:fin - self.debut]


class ConvolutionsBF16(nn.Module):
    def __init__(self, bloc):
        super().__init__()
        self.bloc = bloc

    def forward(self, entrees):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return self.bloc(entrees).float()


def adapter_reseaux(reseaux, resolution, appareil):
    facteur = resolution // 32
    encodeur = encodeur_convolutionnel()
    premier = convolution(facteur ** 2, 32, 2, 1)
    decodeur = decodeur_convolutionnel(128, 32)
    dernier = deconvolution(32, facteur ** 2, 2, 1)
    blocs = {
        "encodeur": nn.Sequential(nn.PixelUnshuffle(facteur), premier, *list(encodeur.children())[1:]),
        "decodeur": nn.Sequential(*list(decodeur.children())[:-1], dernier, nn.PixelShuffle(facteur)),
    }
    reseaux.update({nom: ConvolutionsBF16(bloc.to(device=appareil, memory_format=torch.channels_last))
                    for nom, bloc in blocs.items()})


def score_par_surface(resolution, compiler):
    diviseur = (resolution // 32) ** 2
    limite = math.log(999_999)

    def score_2d(image, logits):
        logits = logits.clamp(-limite, limite)
        return (image * logits - F.softplus(logits)).sum(dim=(1, 2)) / diviseur

    score = torch.compile(score_2d, fullgraph=True, dynamic=False) if compiler else score_2d

    def score_image(image, logits):
        # Les vues 2D et 3D ont les mêmes strides pendant le préchauffage et la capture.
        return score(image[0, 0], logits[:, 0])

    return score_image
