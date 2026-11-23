"""La simulation de Quentin, avec une allocation pour toute la vidéo."""

import numpy as np


def generer_video(nombre_images, graine=42):
    if nombre_images < 1:
        raise ValueError("La vidéo doit contenir au moins une image.")
    alea = np.random.RandomState(graine)
    x, y = float(alea.uniform()), 5.0
    bruits = alea.normal(0, np.sqrt(0.004), (nombre_images - 1, 2))
    direction = -1
    video = np.zeros((nombre_images, 32, 32, 1), dtype=np.float32)
    for t, image in enumerate(video):
        if t:
            bruit_x, bruit_y = bruits[t - 1]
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
        colonne, ligne = round(31 * x), 31 - round((31 / 5) * y)
        image[max(0, ligne - 1):ligne + 2, max(0, colonne - 2):colonne + 3, 0] = 1
        image[max(0, ligne - 2):ligne + 3, max(0, colonne - 1):colonne + 2, 0] = 1
        image[8:24, 1:31, 0] = 0.5
    return video
