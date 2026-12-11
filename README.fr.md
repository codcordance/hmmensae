# Hidden Markov models and Sequential Monte-Carlo methods project

Un projet de Aurélien TARROUX, Émile GUILLAUME, Quentin COMMELIN et Rémy SIAHAAN--GENSOLLEN. [English version](README.md)

Nous reproduisons l’expérience de l’agent en mouvement de la section 5.3. Après 61 observations, le modèle génère 87 images où l’agent disparaît derrière l’occulteur puis réapparaît. [Article](https://proceedings.mlr.press/v235/mastrototaro24a.html) · [Code des auteurs](https://bitbucket.org/amastrot/ovsmc/)

| Version | Modifications | Durée sur RTX 5050 Laptop |
| --- | --- | --- |
| TensorFlow original | VRNN convolutionnel des auteurs, GRU de 32 unités et latent de 128 dimensions. | 11 h 37 min 47 s. Le calcul produit des NaN en fin d’entraînement. |
| TensorFlow en graphe | Même réseau et 99 999 mises à jour. Nous traçons chaque mise à jour et calculons le score de Bernoulli à partir des logits lorsque le sigmoid s’arrondit à 0 ou 1. | 2 h 17 min 25 s d’entraînement, compilation et reprise comprises. |
| Torch BF16 mixte | Décodeur spatial, GRU de 24 unités, latent de 32 dimensions et proposition ReGLU. | 18,08 s à froid · 4,07–5,58 s à chaud. |
| Torch FP8 mixte | Décodeur spatial, GRU de 32 unités et latent de 32 dimensions. Nous compilons la proposition à porte sigmoïde avec `torch.compile`. | 14,73–18,43 s à froid · 3,57–4,52 s à chaud. |

Les deux variantes Torch apprennent sur environ 50 000 images réparties en segments parallèles. Nous ajustons la diffusion horizontale sur la vidéo d’apprentissage. Les deux variantes reproduisent l’occultation et la réapparition. Sur chacun des huit lots, soit 460 clips, les intervalles appariés à 95 % restent dans nos marges de présence, de vitesse et de nombre de traversées. [Mesures de validation](data/reference_validation.csv)

Les temps Torch incluent l’entraînement et la sauvegarde des cinq trajectoires. À chaud, chaque essai repart de poids neufs dans un processus Python et CUDA déjà initialisé.

## Utilisation

Utilisez Linux ou WSL2 avec un GPU NVIDIA, [uv](https://docs.astral.sh/uv/) et un compilateur C. Le premier lancement installe l’environnement et écrit les résultats dans `results/reproduction/`.

```bash
./run bf16 --validate
./run fp8 --validate
./run tensorflow-graph
./run tensorflow-original
```

L’option `--validate` ajoute les contrôles sur les 460 clips. La commande `./run tensorflow-graph --steps 43` vérifie le lancement TensorFlow.

## Torch à résolution native

```bash
./run fp8 --resolution 2048 --score-grid 64 --frames 262144 --seed 10002 \
  --native-horizontal --validate --output results/native-2048
./run fp8 --checkpoint results/native-2048/model.pt --native-horizontal \
  --observed 64 --future 512 --cohort fresh40 --cohort phase40 --output results/native-2048-long
```

Le simulateur et le décodeur utilisent une grille de 2 048 × 2 048 pixels. Le modèle calcule les moments des pixels visibles sur cette grille. Il évalue le score d’entraînement et réinjecte ses prédictions sur une grille de 64 × 64, avec la luminosité moyenne de chaque cellule comme cible. Les images natives sont calculées directement à partir des probabilités du décodeur spatial. La scène conserve l’occulteur fixe et la marche aléatoire horizontale ajustée sur les données. Le réseau récurrent apprend le mouvement vertical.

La première commande entraîne le modèle à partir de poids neufs sur 262 144 images distinctes, parcourues trois fois, avec 12 lags. Elle évalue ensuite 460 clips indépendants, avec 61 images de conditionnement et 87 images générées. L’entraînement a pris 16,68 s sur une RTX 5050 Laptop. Le modèle passe 24 contrôles sur 24, avec deux rebonds visibles dans 2 264 générations sur 2 300.

La seconde commande génère 512 images après 64 observations avec les mêmes poids. Les 400 générations montrent des rebonds aux deux parois et quatre contrôles sur six passent. Les intervalles sur le nombre de traversées de l’occulteur dépassent la marge fixée. Le temps d’entraînement figure dans `training.json` et les mesures dans `validation.csv` et `native-audit.json`. [Run W&B](https://forge.coreweave.com/wandb/hmmensae/hmmensae/runs/fp8native2048-262144-s10002) · [Vidéo avec graphe de hauteur synchronisé](https://api.forge.coreweave.com/files/hmmensae/images/projects/45572521/learning-to-bounce-fp8-2048-262144-512-with-height.mp4)

Avec FFmpeg installé, cette commande produit la vidéo comparée au simulateur et le graphe de hauteur synchronisé. [Mesures enregistrées](data/native_validation/)

```bash
uv run --locked --project torch --with pillow python -m ovsmc.render_native \
  results/native-2048-long/holdout-example.npz results/native-2048-long/forecast.mp4 \
  --training-frames 262144
```

## Licence

[MIT](LICENSE) pour le code du projet. Le lanceur récupère le code des auteurs à partir de sa révision d’origine.
