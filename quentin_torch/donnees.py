"""La simulation de Quentin, avec une allocation pour toute la vidéo."""

import numpy as np


ECART_TYPE = float(np.sqrt(0.004))


def positions_video(nombre_images, graine=42, *, bruit=ECART_TYPE):
    if nombre_images < 1:
        raise ValueError("La vidéo doit contenir au moins une image.")
    alea = np.random.RandomState(graine)
    x, y = float(alea.uniform()), 5.0
    bruits = alea.normal(0, bruit, (nombre_images - 1, 2))
    direction = -1
    yield x, y
    for bruit_x, bruit_y in bruits:
        x = x + bruit_x
        y = y + direction * 0.15 + bruit_y
        if x > 1:
            x = 2 - x
        if x < 0:
            x = -x
        if y > 5:
            y, direction = 10 - y, -1
        if y < 0:
            y, direction = -y, 1
        yield x, y


def generer_video(nombre_images, graine=42, *, bruit=ECART_TYPE):
    video = np.zeros((nombre_images, 32, 32, 1), dtype=np.float32)
    for image, (x, y) in zip(video, positions_video(nombre_images, graine, bruit=bruit), strict=True):
        colonne, ligne = round(31 * x), 31 - round((31 / 5) * y)
        image[max(0, ligne - 1):ligne + 2, max(0, colonne - 2):colonne + 3, 0] = 1
        image[max(0, ligne - 2):ligne + 3, max(0, colonne - 1):colonne + 2, 0] = 1
        image[8:24, 1:31, 0] = 0.5
    return video
