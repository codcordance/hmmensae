"""Courbes et images du run long, calculées à partir des mesures du filtre."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def lissage(mesures, debut, fenetre):
    """Moyenne glissante causale par colonne, y compris au début de la vidéo."""
    origine = max(0, debut - fenetre + 1)
    cumul = np.cumsum(mesures[origine:], axis=0, dtype=np.float64)
    cumul = np.concatenate((np.zeros_like(cumul[:1]), cumul))
    fin = np.arange(debut - origine + 1, len(cumul))
    debut_fenetre = np.maximum(0, fin - fenetre)
    return (cumul[fin] - cumul[debut_fenetre]) / (fin - debut_fenetre)[:, None]


def bilan_bloc(mesures, video, debut, particules, intervalle):
    fin = len(mesures)
    debut_bloc = max(0, (fin // intervalle) * intervalle - 1)
    origine = min(debut, debut_bloc)
    bloc = mesures[debut_bloc:]
    ess = bloc[:, 2]
    erreurs = bloc[:, 3]
    if isinstance(video, np.ndarray):
        pixels_agent_visibles = (video[origine + 1:fin + 1] == 1).sum(axis=(1, 2, 3))
    else:
        pixels_agent_visibles = video.pixels_visibles(origine + 1, fin + 1)
    visible = pixels_agent_visibles[debut_bloc - origine:] > 0
    bilan = {
        "bloc/ess_p10": float(np.quantile(ess, 0.1)),
        "bloc/ess_mediane": float(np.median(ess)),
        "bloc/ess_p90": float(np.quantile(ess, 0.9)),
        "bloc/fraction_ess_sous_demi_N": float(np.mean(ess < particules / 2)),
        "bloc/erreur_visible_p90": float(np.quantile(erreurs, 0.9)),
        "bloc/fraction_agent_visible": float(visible.mean()),
    }
    for masque, nom in ((visible, "agent_visible"), (~visible, "agent_occulte")):
        if masque.any():
            bilan[f"bloc/erreur_{nom}"] = float(erreurs[masque].mean())
    return pixels_agent_visibles[debut - origine:], bilan


def diagnostic_visuel(image, checkpoint, *, anglais=False):
    """Reconstruction du filtre et trois particules parmi les mieux pondérées."""
    predictions = checkpoint["predictions"].numpy()[:, 0]
    poids = checkpoint["etat"][2].softmax(0).numpy()
    moyenne = np.einsum("i,ijk->jk", poids, predictions)
    ecart_type = np.sqrt(np.einsum("i,ijk->jk", poids, (predictions - moyenne) ** 2))
    erreur = np.ma.array(np.abs(image - moyenne), mask=image == 0.5)
    indices = np.argsort(-poids, kind="stable")[:3]

    figure = Figure(figsize=(11, 5.5), dpi=200 if image.shape[0] >= 512 else 100, layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots(2, 4)
    titre = "Filtered reconstruction · frame" if anglais else "Reconstruction filtrée · image"
    figure.suptitle(f"{titre} {checkpoint['prochain_instant']:,}")
    titres = (("Observation", "Weighted prediction", "Visible absolute error", "Particle standard deviation")
              if anglais else ("Image observée", "Moyenne pondérée", "Erreur absolue visible", "Écart-type des particules"))
    cartes = [
        (image, titres[0], "gray", 1),
        (moyenne, titres[1], "gray", 1),
        (erreur, titres[2], "magma", 1),
        (ecart_type, titres[3], "magma", 0.5),
    ]
    particule, poids_nom = ("Particle", "weight") if anglais else ("Particule", "poids")
    cartes.extend((predictions[i], f"{particule} {i + 1} · {poids_nom} {poids[i]:.1%}", "gray", 1) for i in indices)
    for axe, (valeurs, titre, palette, maximum) in zip(axes.flat, cartes):
        axe.imshow(valeurs, cmap=palette, vmin=0, vmax=maximum, interpolation="nearest")
        axe.set_title(titre, fontsize=10)
        axe.set_axis_off()
    axe = axes[-1, -1]
    axe.bar(np.arange(1, len(poids) + 1), np.sort(poids)[::-1], width=0.8)
    titres_poids = ("Normalized weights", "Rank", "Weight") if anglais else ("Poids normalisés", "Rang", "Poids")
    axe.set(title=titres_poids[0], xlabel=titres_poids[1], ylabel=titres_poids[2], ylim=(0, 1))
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
