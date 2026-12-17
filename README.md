# Générateur de vêtements par diffusion (DDPM) sur Fashion-MNIST

Projet final du module **IA générative** (ESEO, 2026-2027, K. Kadri).

**Auteurs** : Hugo BEN OLIEL, Téano LETEURTRE

> Preuve de concept : un modèle de diffusion **entraîné de zéro** qui génère de nouvelles images de
> vêtements 28×28 d'une catégorie choisie (« 16 baskets inédites »), avec évaluation quantitative de la
> qualité, de la diversité et de la nouveauté des images.

## Sommaire
1. [Problématique](#1-problématique)
2. [Données](#2-données)
3. [Modèle](#3-modèle)
4. [Installation et exécution](#4-installation-et-exécution)
5. [Résultats](#5-résultats)
6. [Limites et améliorations](#6-limites-et-améliorations)
7. [Contributions, sources et outils](#7-contributions-sources-et-outils)

## 1. Problématique
| | |
|---|---|
| **Ce qui est généré** | des images de vêtements 28×28 en niveaux de gris |
| **Usage visé** | produire des visuels de prototypage ou des données synthétiques pour une catégorie d'articles |
| **Entrées** | une classe (T-shirt, pantalon, … ou « aucune »), une graine, un poids de guidage *w* |
| **Sortie** | une ou plusieurs images nouvelles |

**Pourquoi un modèle de diffusion ?** C'est la famille de référence actuelle pour générer des images.
Sa perte est une simple erreur quadratique sur le bruit, ce qui rend l'entraînement stable (pas de jeu
adversarial comme dans un GAN), et ses images sont plus nettes que celles d'un VAE. Contrepartie
assumée : la génération est lente (1 000 passages du réseau par image).

## 2. Données
- **Dataset Kaggle** : [zalando-research/fashionmnist](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
- **Licence** : MIT (Zalando Research). Les données ne sont pas copiées dans ce dépôt : elles sont
  téléchargées à l'exécution avec `kagglehub` (ou, sans accès à Kaggle, la copie officielle identique via `torchvision`).
- **Taille** : 70 000 images 28×28, 10 classes équilibrées.
- **Découpage, fait avant toute transformation** : train 55 000 / validation 5 000 (tirée dans le train,
  graine 42) / test officiel 10 000, **jamais utilisé à l'entraînement**, réservé à l'évaluation.
- **Prétraitement** : pixels ramenés linéairement de [0, 255] à [-1, 1]. Aucune statistique calculée sur
  les données, donc pas de fuite possible. Pas d'augmentation.

Détails et figures : [`notebooks/01_donnees.ipynb`](notebooks/01_donnees.ipynb).

## 3. Modèle
**DDPM conditionnel avec classifier-free guidance** (Ho et al. 2020 ; Ho & Salimans 2022).

- **Processus direct** : on bruite une image en T = 1 000 pas,
  q(x_t | x_0) = N(√ᾱ_t · x_0, (1 − ᾱ_t) I).
- **Réseau** : U-Net de 6,5 M de paramètres (28×28 → 14×14 → 7×7, 64-128-128 canaux, 2 blocs résiduels
  par niveau, self-attention à 7×7). Il reçoit x_t, le pas t (encodage sinusoïdal) et la classe y
  (embedding), et **prédit le bruit ε** ajouté.
- **Perte** : MSE entre le bruit réel et le bruit prédit, t tiré uniformément.
- **Classifier-free guidance** : 10 % des images d'entraînement sont vues sans leur classe. À la
  génération : ε̂ = ε_aucune + w (ε_classe − ε_aucune).
- **Génération** : on part d'un bruit pur et on débruite 1 000 fois (échantillonnage ancestral DDPM).
- **Entraînement** : 40 époques, lot 128, AdamW lr 2e-4 (warmup 1 000 pas), poids EMA 0,9995,
  bfloat16 sur GPU, graine 42.

**Deux réglages comparés**, identiques sauf le **calendrier de bruit** :
[`configs/linear.yaml`](configs/linear.yaml) (β linéaire, article DDPM) et
[`configs/cosine.yaml`](configs/cosine.yaml) (ᾱ cosinus, Nichol & Dhariwal 2021).
Un troisième réglage, sans réentraînement, est étudié à la génération : le poids de guidage *w* (0 à 5).

## 4. Installation et exécution
### Sur Google Colab (recommandé, GPU)
Ouvrir les notebooks dans l'ordre, runtime **GPU** (testé sur L4). Chacun clone ce dépôt et garde
données, modèles et résultats dans `MyDrive/GenAI_DDPM` : une déconnexion ne fait pas perdre le travail.

| Notebook | Contenu | Durée (L4) |
|---|---|---|
| [01_donnees](notebooks/01_donnees.ipynb) | problématique, dataset, découpage, processus de bruitage | 1 min |
| [02_entrainement](notebooks/02_entrainement.ipynb) | architecture, entraînement des 2 configurations, courbes de perte | ≈ 40 min |
| [03_evaluation](notebooks/03_evaluation.ipynb) | génération non triée, mesures, voisins, débruitage, effet de *w* | ≈ 45 min |
| [04_demo](notebooks/04_demo.ipynb) | **POC** : interface interactive avec le modèle fourni dans `checkpoints/` | 1 min |

### En local
```bash
pip install -r requirements.txt
python -m src.train --config configs/cosine.yaml          # entraîner (GPU conseillé)
python -m src.sample --run checkpoints/ddpm_cosine --classe Basket --n 16 --guidance 2 --seed 0
python app/app.py                                          # interface web Gradio (facultative)
```
`--classe` accepte un nom de classe, un indice 0-9, `toutes` ou `aucune`.

### Structure du dépôt
```
configs/       les deux configurations comparées (hyperparamètres + graine)
src/           code : données, U-Net, diffusion, entraînement, génération, classifieur et mesures d'évaluation
notebooks/     les 4 notebooks, dans l'ordre d'exécution
checkpoints/   poids EMA des modèles entraînés + config + historique
results/       figures et mesures (metrics.json, CSV)
app/           interface Gradio facultative
```

## 5. Résultats
> Section complétée après l'exécution complète sur Colab.

## 6. Limites et améliorations
> Section complétée après l'exécution complète sur Colab.

## 7. Contributions, sources et outils
### Contributions
| Membre | Contributions |
|---|---|
| Hugo BEN OLIEL | à compléter |
| Téano LETEURTRE | à compléter |

### Références
- J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020.
- J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance*. 2022.
- A. Nichol, P. Dhariwal. *Improved Denoising Diffusion Probabilistic Models*. ICML 2021.
- H. Xiao, K. Rasul, R. Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. 2017.

### Outils
PyTorch, NumPy, pandas, Matplotlib, kagglehub, Gradio, Google Colab (GPU NVIDIA L4).
Un assistant d'IA (Claude, Anthropic) a été utilisé pour aider à écrire le code et la documentation ;
les choix, l'exécution des expériences et l'analyse des résultats sont les nôtres.
