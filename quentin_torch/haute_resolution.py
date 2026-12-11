"""Vidéo rendue à la volée et convolutions à sous-pixels pour les grands formats."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .donnees import ECART_TYPE, positions_video
from .reseaux import convolution, decodeur_convolutionnel, deconvolution, encodeur_convolutionnel


class VideoHauteResolution:
    def __init__(self, nombre, resolution, graine, *, disque=False, diametre=0.05, bruit=ECART_TYPE):
        self.resolution = resolution
        facteur = resolution // 32
        positions = np.array(list(positions_video(nombre, graine, bruit=bruit)))
        centres = facteur * (positions * (31, -31 / 5) + (0.5, 31.5)) - 0.5
        rayons = facteur * np.array(((2.5, 1.5), (1.5, 2.5)))
        self.bornes = np.ceil(centres[:, None, None, :] + np.stack((-rayons, rayons))).astype(np.int16)
        rayon = diametre / 2
        self.rayon = rayon * resolution if disque else None
        if disque:
            self.bornes = ((rayon + (1 - diametre) * (positions * (1, -1 / 5) + (0, 1)))
                           * resolution - 0.5).astype(np.float32)
        self.min_occulteur = (facteur, 8 * facteur)
        self.max_occulteur = (31 * facteur, 24 * facteur)

    def image(self, indice):
        image = np.zeros((self.resolution, self.resolution), dtype=np.float32)
        if self.rayon is None:
            minima, maxima = np.clip(self.bornes[indice], 0, self.resolution)
            for (x0, y0), (x1, y1) in zip(minima, maxima, strict=True):
                image[y0:y1, x0:x1] = 1
        else:
            for ligne, gauche, droite in zip(*self._lignes_disque(indice, indice + 1), strict=True):
                image[ligne.item(), gauche.item():droite.item()] = 1
        x0, y0 = self.min_occulteur
        x1, y1 = self.max_occulteur
        image[y0:y1, x0:x1] = 0.5
        return image

    def _lignes_disque(self, debut, fin):
        x, y = self.bornes[debut:fin].T
        marge = math.ceil(self.rayon)
        lignes = np.floor(y).astype(np.int32)[None, :] + np.arange(-marge, marge + 2)[:, None]
        reste = self.rayon ** 2 - (lignes - y.astype(np.float64)) ** 2
        demi_largeur = np.sqrt(np.maximum(0, reste))
        gauche = np.ceil(x - demi_largeur).astype(np.int32).clip(0, self.resolution)
        droite = (np.floor(x + demi_largeur).astype(np.int32) + 1).clip(0, self.resolution)
        droite = np.where(reste >= 0, droite, gauche)
        return lignes.clip(0, self.resolution - 1), gauche, droite

    def pixels_visibles(self, debut, fin):
        if self.rayon is not None:
            lignes, gauche, droite = self._lignes_disque(debut, fin)
            x0, y0 = self.min_occulteur
            x1, y1 = self.max_occulteur
            cache = (lignes >= y0) & (lignes < y1)
            occulte = (np.minimum(droite, x1) - np.maximum(gauche, x0)).clip(min=0) * cache
            return (droite - gauche - occulte).sum(axis=0)
        minima, maxima = np.clip(self.bornes[debut:fin], 0, self.resolution).astype(np.int32).transpose(1, 0, 2, 3)

        def aire_union(a, b):
            rectangles = np.maximum(b - a, 0).prod(axis=-1).sum(axis=-1)
            intersection = np.maximum(b.min(axis=1) - a.max(axis=1), 0).prod(axis=-1)
            return rectangles - intersection

        return (aire_union(minima, maxima)
                - aire_union(np.maximum(minima, self.min_occulteur), np.minimum(maxima, self.max_occulteur)))


class DisqueSousPixels:
    """Native raster and first convolution for a disk on a fixed background."""

    def __init__(self, video, appareil):
        self.facteur = video.resolution // 32
        self.rayon = video.rayon
        self.phase = torch.arange(self.facteur, device=appareil)
        self.cases = torch.arange(32, device=appareil)
        voisinage = math.ceil(self.rayon / self.facteur)
        self.voisins = torch.arange(-voisinage, voisinage + 1, device=appareil)
        self.noyau = torch.arange(4, device=appareil)
        x0, y0 = (n // self.facteur for n in video.min_occulteur)
        x1, y1 = (n // self.facteur for n in video.max_occulteur)
        x, y = self.cases[None, :], self.cases[:, None]
        self.fond = ((x >= x0) & (x < x1) & (y >= y0) & (y < y1))
        self.image = torch.compile(self._image, fullgraph=True, dynamic=False)

    def _image(self, centres):
        pixels = self.cases[:, None] * self.facteur + self.phase
        x, y = centres[0].double().unbind()
        couvre = ((pixels[:, None, :, None] - y).square()
                  + (pixels[None, :, None, :] - x).square()) <= self.rayon ** 2
        valeurs = torch.where(self.fond[:, :, None, None], 0.5, couvre.bfloat16())
        return valeurs.flatten(2).permute(2, 0, 1).unsqueeze(0)

    def premiere_convolution(self, centres, conv):
        x, y = centres.double().unbind(dim=1)
        cases_x = (x[:, None] / self.facteur).floor().long() + self.voisins
        cases_y = (y[:, None] / self.facteur).floor().long() + self.voisins
        dx = cases_x[:, :, None] * self.facteur + self.phase - x[:, None, None]
        dy = cases_y[:, :, None] * self.facteur + self.phase - y[:, None, None]
        disque = (dy[:, :, None, :, None].square() + dx[:, None, :, None, :].square()) <= self.rayon ** 2
        lignes = cases_y[:, :, None].expand_as(disque[..., 0, 0]).flatten(1)
        colonnes = cases_x[:, None, :].expand_as(disque[..., 0, 0]).flatten(1)
        fond = self.fond[lignes.clamp(0, 31), colonnes.clamp(0, 31)]
        valide = ((0 <= lignes) & (lignes < 32) & (0 <= colonnes) & (colonnes < 32) & ~fond)
        patchs = (disque.flatten(1, 2).flatten(2) & valide[:, :, None]).to(torch.bfloat16)

        # Each occupied cell contributes to at most four output cells of the stride-2 convolution.
        poids = conv.weight.permute(0, 2, 3, 1).flatten(0, 2)
        produits = F.linear(patchs, poids).unflatten(-1, (conv.out_channels, 16)).transpose(2, 3)
        parite_y, parite_x = (lignes + 1) % 2, (colonnes + 1) % 2
        ky = parite_y[:, :, None] + 2 * (self.noyau // 2)
        kx = parite_x[:, :, None] + 2 * (self.noyau % 2)
        oy = (lignes[:, :, None] + 1 - ky) // 2
        ox = (colonnes[:, :, None] + 1 - kx) // 2
        yx = (oy.clamp(0, 15) * 16 + ox.clamp(0, 15)).flatten(1)
        utilise = (0 <= oy) & (oy < 16) & (0 <= ox) & (ox < 16)
        indices = (ky * 4 + kx).unsqueeze(-1).expand(-1, -1, -1, conv.out_channels)
        valeurs = (produits.gather(2, indices).float() * utilise.unsqueeze(-1)).flatten(1, 2)
        activations = valeurs.new_zeros((len(centres), 256, conv.out_channels))
        activations = activations.scatter_add(1, yx.unsqueeze(-1).expand_as(valeurs), valeurs)
        fond = F.conv2d(self.fond[None, None].float() * 0.5,
                        conv.weight.bfloat16().float().sum(1, keepdim=True), stride=2, padding=1)
        activations = activations.unflatten(1, (16, 16)).permute(0, 3, 1, 2)
        return (activations + fond.float() + conv.bias[None, :, None, None]).bfloat16()


class FenetresRendues:
    def __init__(self, bornes, video, lags, appareil, *, compact=False):
        self.bornes = torch.as_tensor(bornes, device=appareil)
        self.taille_bloc = lags + min(128, max(8, 32 * 1024 ** 2 // video.resolution ** 2))
        self.compact = compact
        self.x = torch.arange(video.resolution, device=appareil).reshape(1, 1, -1)
        self.y = self.x.transpose(1, 2)
        x0, y0 = video.min_occulteur
        x1, y1 = video.max_occulteur
        self.occulteur = (self.x >= x0) & (self.x < x1) & (self.y >= y0) & (self.y < y1)
        if compact:
            facteur = video.resolution // 32
            # Directly render the subpixel channels in NHWC order for cuDNN.
            self.x = self.x.reshape(1, 1, 32, 1, facteur)
            self.y = self.y.reshape(1, 32, 1, facteur, 1)
            self.occulteur = self.occulteur.reshape(1, 32, facteur, 32, facteur).transpose(2, 3)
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
                forme = (-1,) + (1,) * (self.x.ndim - 1)
                x0, y0 = (b.reshape(forme) for b in minima[:, i].unbind(dim=1))
                x1, y1 = (b.reshape(forme) for b in maxima[:, i].unbind(dim=1))
                return (self.x >= x0) & (self.x < x1) & (self.y >= y0) & (self.y < y1)

            agent = rectangle(0) | rectangle(1)
            if self.compact:
                pixels = torch.where(self.occulteur, 0.5, agent.to(torch.bfloat16))
                self.cache = pixels.flatten(3).permute(0, 3, 1, 2)
            else:
                self.cache = torch.where(self.occulteur, 0.5, agent.float()).unsqueeze(1)
        return self.cache[debut - self.debut:fin - self.debut]


class ConvolutionsBF16(nn.Module):
    def __init__(self, bloc, *, compact=None, rendu=None):
        super().__init__()
        self.bloc = bloc
        self.compact = compact
        self.rendu = rendu

    def forward(self, entrees):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            if self.rendu is not None:
                premier = self.rendu.premiere_convolution(entrees, self.bloc[1])
                return self.bloc[2:](premier).float()
            if self.compact == "decodeur":
                return self.bloc[:-1](entrees)
            if self.compact == "encodeur":
                return self.bloc[1:](entrees).float()
            return self.bloc(entrees).float()


def adapter_reseaux(reseaux, resolution, appareil, *, compact=False, rendu=None):
    facteur = resolution // 32
    encodeur = encodeur_convolutionnel()
    premier = convolution(facteur ** 2, 32, 2, 1)
    decodeur = decodeur_convolutionnel(128, 32)
    dernier = deconvolution(32, facteur ** 2, 2, 1)
    blocs = {
        "encodeur": nn.Sequential(nn.PixelUnshuffle(facteur), premier, *list(encodeur.children())[1:]),
        "decodeur": nn.Sequential(*list(decodeur.children())[:-1], dernier, nn.PixelShuffle(facteur)),
    }
    reseaux.update({nom: ConvolutionsBF16(bloc.to(device=appareil, memory_format=torch.channels_last),
                                         compact=nom if compact else None,
                                         rendu=rendu if nom == "encodeur" else None)
                    for nom, bloc in blocs.items()})


def poids_haute_resolution(poids, resolution):
    """Lift a 32-pixel checkpoint to independent native subpixel channels."""
    phases = (resolution // 32) ** 2
    transferes = dict(poids, encodeur={}, decodeur={})
    for nom, valeur in poids["encodeur"].items():
        indice, champ = nom.split(".", maxsplit=1)
        if indice == "0" and champ == "weight":
            valeur = valeur.repeat(1, phases, 1, 1) / phases
        transferes["encodeur"][f"bloc.{int(indice) + 1}.{champ}"] = valeur
    dernier = max(int(nom.split(".", maxsplit=1)[0]) for nom in poids["decodeur"])
    for nom, valeur in poids["decodeur"].items():
        if nom == f"{dernier}.weight":
            valeur = valeur.repeat(1, phases, 1, 1)
        elif nom == f"{dernier}.bias":
            valeur = valeur.repeat(phases)
        transferes["decodeur"][f"bloc.{nom}"] = valeur
    return transferes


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


def diagnostics_compacts(resolution, poids_disque=1.0):
    """Bernoulli likelihood and posterior error in the native subpixel layout."""
    facteur = resolution // 32
    limite = math.log(999_999)

    def score(image, logits):
        valeurs = logits.float().clamp(-limite, limite)
        scores = image * valeurs - F.softplus(valeurs)
        if poids_disque != 1:
            poids = 1 + (poids_disque - 1) * (image > .75)
            return (scores * poids).sum(dim=(1, 2, 3)) / (facteur ** 2 * poids.mean())
        return scores.sum(dim=(1, 2, 3)) / facteur ** 2

    def erreur(image, logits, poids):
        moyenne = (poids[:, None, None, None] * logits.float().sigmoid()).sum(0)
        visible = image[0] != 0.5
        return ((moyenne - image[0]).square() * visible).sum() / visible.sum()

    def predictions(logits):
        # Small diagnostic previews are computed only at checkpoint time.
        echelle = max(1, resolution // 256)
        return torch.cat([
            F.avg_pool2d(F.pixel_shuffle(bloc.float().sigmoid(), facteur), echelle)
            for bloc in logits.split(2)
        ])

    return (torch.compile(score, fullgraph=True, dynamic=False),
            torch.compile(erreur, fullgraph=True, dynamic=False), predictions)
