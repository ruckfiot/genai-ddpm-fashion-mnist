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
Un troisième réglage, sans réentraînement, est étudié à la génération : le poids de guidage *w* (0, 1, 2 et 4).

## 4. Installation et exécution
### Sur Google Colab (recommandé, GPU)
Ouvrir les notebooks dans l'ordre, runtime **GPU** (testé sur L4). Chacun clone ce dépôt et garde
données, modèles et résultats dans `MyDrive/GenAI_DDPM` : une déconnexion ne fait pas perdre le travail.

| Notebook | Contenu | Durée (L4) |
|---|---|---|
| [01_donnees](notebooks/01_donnees.ipynb) | problématique, dataset, découpage, processus de bruitage | 1 min |
| [02_entrainement](notebooks/02_entrainement.ipynb) | architecture, entraînement des 2 configurations, courbes de perte | ≈ 66 min |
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
Sur CPU (sans GPU), générer 4 images prend environ 1 minute (1 000 étapes de débruitage).

Les poids fournis dans `checkpoints/` sont stockés en float16 (`scripts/export_poids.py`) pour rester
sous la taille conseillée par GitHub ; ils sont rechargés en float32, ce qui ne change pas la génération.

### Structure du dépôt
```
configs/       les deux configurations comparées (hyperparamètres + graine)
src/           code : données, U-Net, diffusion, entraînement, génération, classifieur et mesures d'évaluation
notebooks/     les 4 notebooks, dans l'ordre d'exécution
checkpoints/   poids EMA des modèles entraînés (float16, 13 Mo chacun) + config + historique
results/       figures et mesures (metrics.json, CSV)
app/           interface Gradio facultative
```

## 5. Résultats
Exécution complète sur Google Colab Pro, GPU **NVIDIA L4** (22 Go), PyTorch 2.14, CUDA 13.0.
Données téléchargées depuis Kaggle. Toutes les valeurs ci-dessous viennent de
[`results/metrics.json`](results/metrics.json) et des notebooks exécutés.

### Entraînement
| Réglage | Paramètres | Pas | Durée (L4) | Mémoire GPU max | MSE validation finale (EMA) |
|---|---|---|---|---|---|
| linéaire | 6,47 M | 17 160 | 32,7 min | 1,9 Go | 0,0344 |
| cosinus | 6,47 M | 17 160 | 33,2 min | 1,9 Go | 0,0627 |

![Courbes de perte](results/nb2_courbes_perte.png)

Les courbes convergent sans sur-apprentissage (validation ≈ train). Les deux MSE ne sont **pas comparables**
entre elles : avec le cosinus, davantage de pas ont un bruit modéré, plus difficile à prédire. On compare donc
les réglages sur les images générées.

### Échantillons non triés
Les 10 premières images générées de chaque classe, sans aucune sélection (calendrier cosinus, *w* = 2) :

![Échantillons non triés](results/nb3_echantillons_non_tries.png)

### Débruitage pas à pas
La silhouette apparaît vers t ≈ 400-300, les détails (motifs, contours) seulement dans les 100 derniers pas.

![Débruitage](results/nb3_debruitage.png)

### Mesures (1 000 images non triées par modèle, *w* = 2)
| Mesure | Linéaire | Cosinus | Référence réelle |
|---|---|---|---|
| Classe respectée (classifieur indépendant) | **99,2 %** | 98,4 % | 93,3 % (précision du classifieur sur le vrai test) |
| FD-CNN vers le test (bas = mieux) | 66,7 | **60,1** | 4,6 (train réel vs test réel) |
| Distance médiane au plus proche voisin du train | 3,31 | 3,29 | 3,46 (vraies images de test) |
| Part d'images plus proches du train que 95 % du vrai test | 2,9 % | 3,2 % | 5 % par construction |
| Diversité intra-classe | 7,69 | 7,74 | 8,69 |
| Temps de génération (L4, guidage inclus) | 0,66 s/image | 0,66 s/image | |

- **Qualité** : les deux modèles produisent des vêtements reconnaissables de la classe demandée. La seule classe
  en dessous de 95 % est *Chemise* (88-92 %), que le classifieur confond aussi sur de vraies images avec T-shirt, pull et manteau.
- **Nouveauté** : les images générées ne sont pas plus proches du train que de vraies images inédites (2,9-3,2 % sous le
  seuil, contre 5 % attendus pour des images réelles). Les 5 cas les plus proches sont des pantalons, la classe la plus
  uniforme ; ce sont des quasi-doublons plausibles, pas des copies exactes.
- **Calendrier** : le cosinus donne un FD-CNN un peu meilleur (60 contre 67) et une diversité légèrement plus élevée ;
  il est retenu pour la démo. L'écart reste faible à cette résolution.

![Plus proches voisins](results/nb3_voisins.png)
![Distances aux plus proches voisins](results/nb3_distances_voisins.png)

### Effet du guidage *w* (modèle cosinus, 500 images par valeur)
| *w* | Classe respectée | FD-CNN | Diversité intra-classe |
|---|---|---|---|
| 0 (sans condition) | 11 % (hasard ≈ 10 %) | 41,0 | 11,3 (classes mélangées) |
| 1 | 92,4 % | **21,2** | 8,31 |
| 2 | 99,0 % | 65,3 | 7,67 |
| 4 | 100 % | 138,1 | 7,48 |

![Effet du guidage](results/nb3_guidage.png)

C'est le compromis classique du classifier-free guidance : plus *w* est grand, plus les images sont typiques de
leur classe, mais moins elles sont variées. **w = 1** reproduit le mieux la distribution réelle (FD-CNN le plus bas,
diversité la plus proche du réel), **w = 2** garantit presque toujours la bonne classe. La démo utilise *w* = 2 par
défaut (on demande une catégorie précise) et laisse le choix à l'utilisateur.

## 6. Limites et améliorations
- **Mesures** : le FD-CNN dépend du petit classifieur entraîné ici et de la taille des lots (1 000 ou 500 images),
  ce qui le biaise vers le haut ; il sert à comparer nos réglages entre eux, pas à se comparer aux FID publiés.
  La distance en pixels au plus proche voisin ne détecte pas une copie décalée ou retournée.
- **Résolution et domaine** : 28×28 en niveaux de gris ; les motifs fins (imprimés, logos) sont simplifiés ou flous.
- **Diversité** : avec *w* = 2, la diversité intra-classe (7,7) reste inférieure au réel (8,7) : le guidage réduit la variété.
- **Lenteur** : 1 000 passages du réseau par image (0,66 s/image sur L4, 1-2 min pour 16 images sur CPU).
  Un échantillonneur DDIM (50 pas) accélérerait la génération d'un facteur ~20.
- **Expériences** : une seule graine d'entraînement par réglage, faute de temps de calcul ; l'écart linéaire / cosinus
  devrait être confirmé sur plusieurs graines.
- **Incident** : une première exécution de l'évaluation en float32 était trop lente (≈ 4 h estimées). Elle a été
  relancée avec une génération en bfloat16 et des lots plus petits (1 000 images par modèle au lieu de 3 000).
- **Pistes** : DDIM, prédiction de *v* au lieu de ε, entraînement plus long, plus grande résolution (Fashion-MNIST
  agrandi ou autre dataset), guidage variable selon le pas.

## 7. Contributions, sources et outils
### Contributions
| Membre | Contributions |
|---|---|
| Hugo BEN OLIEL | Choix du sujet, du dataset Kaggle et vérification de la licence (notebook 01), Écriture du modèle U-Net et du processus de diffusion (src/), Entraînement des 2 réglages, linéaire et cosinus, avec les courbes de perte (notebook 02) |
| Téano LETEURTRE | Préparation des données et séparation entraînement/test (notebook 01), Évaluation : classifieur, distance de Fréchet, plus proches voisins, diversité (notebook 03), Démo interactive (notebook 04) |
| à deux | README : Hugo rédige la méthode, Téano les résultats et les limites, Test de reproductibilité sur un Colab vierge, chacun sur son compte |

### Références
- J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020.
- J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance*. 2022.
- A. Nichol, P. Dhariwal. *Improved Denoising Diffusion Probabilistic Models*. ICML 2021.
- H. Xiao, K. Rasul, R. Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. 2017.

### Outils
PyTorch, NumPy, pandas, Matplotlib, kagglehub, Gradio, Google Colab (GPU NVIDIA L4).
Un assistant d'IA (Claude, Anthropic) a été utilisé pour aider à écrire le code et la documentation ;
les choix, l'exécution des expériences et l'analyse des résultats sont les nôtres.
