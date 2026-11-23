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

## Notebook de Quentin

[Version Keras de Quentin](moving_agent_fait_maison.ipynb) et [adaptation Torch](moving_agent_torch.ipynb). Le notebook Torch détaille la simulation, le VRNN convolutionnel, le filtre à 40 lags et la reprise sur sauvegarde. Il affiche les pertes, l’ESS, les reconstructions et l’erreur sur les pixels visibles.

```bash
uv run --locked --project torch --group notebook python -m quentin_torch.executer --images 150 --appareil cuda
```

Retirez `--images 150` pour utiliser les 9 999 images du notebook. Sans `--appareil cuda`, le lanceur choisit CUDA quand il est disponible. Le notebook exécuté, les états du filtre et le CSV de suivi sont dans `results/quentin/`.

Ajoutez `--wandb-project hmmensae` pour suivre les pertes, l’ESS, l’erreur visible et les lags effectifs dans W&B. `--lags 20` change la fenêtre de l’essai. Pour garder le journal local, préfixez la commande par `WANDB_MODE=offline`.

### Entraînement sur 100 000 images

Créez le projet privé `hmmensae` dans W&B Models. Remplacez `TON_ESPACE` par le nom du compte ou de l’équipe dans l’URL du projet.

```bash
uv run --locked --project torch --group notebook wandb login --verify
uv run --locked --project torch --group notebook python -m quentin_torch.run_long --entite TON_ESPACE --appareil cuda --verifier
uv run --locked --project torch --group notebook python -m quentin_torch.run_long --entite TON_ESPACE --appareil cuda
```

L’entraînement part de poids neufs et utilise 40 lags. Il sauvegarde un point de reprise toutes les 1 000 images dans `results/quentin/long-100000-lag40/`. Relancez la même commande pour reprendre sur le même appareil et dans le même run W&B. Utilisez `--dossier` pour démarrer un nouvel essai.

W&B affiche les courbes brutes et lissées sur 100 et 1 000 images, les quantiles d’ESS et l’erreur sur les pixels visibles selon que l’agent est visible ou entièrement occulté. Chaque sauvegarde ajoute une image avec l’observation, la reconstruction pondérée, son erreur et son incertitude, ainsi que les trois particules de poids maximal.

Pour l’expérience haute résolution, ajoutez `--appareil cuda --resolution 1024 --compiler-score`. La vidéo est rendue par blocs, les convolutions utilisent BF16 et le score des pixels est ramené à la surface de référence de 32 × 32. Les poids sont conservés aux images 1 000, 10 000, 25 000, 50 000 et 100 000 lorsque le point de reprise tombe sur ces jalons.

Sur RTX 5050 Laptop, cet essai a pris 6 min 30 s d’entraînement et 7 min 28 s jusqu’à la fin de la synchronisation. L’erreur visible mesure la reconstruction filtrée après observation de l’image courante. La génération autonome de la section 5.3 fait l’objet du protocole de validation présenté plus haut.

## Licence

[MIT](LICENSE) pour le code du projet. Le lanceur récupère le code des auteurs à partir de sa révision d’origine.
