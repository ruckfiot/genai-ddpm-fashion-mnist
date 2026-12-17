"""Évaluation d'un modèle entraîné : génère un lot NON trié d'images puis calcule les mesures.

Toutes les images générées sont gardées (aucune sélection sur la qualité), conformément au guide.
"""
import time

import numpy as np
import torch

from .classifier import predict
from .metrics import frechet_distance, intra_class_diversity, nearest_neighbors
from .sample import generate


def generate_many(model, diffusion, n_per_class, guidance, seed=0, batch=1000):
    """n_per_class images pour chacune des 10 classes, par lots, avec une graine fixe."""
    imgs, labels = [], []
    per_batch = max(1, batch // 10)
    k = 0
    t0 = time.time()
    while k < n_per_class:
        m = min(per_batch, n_per_class - k)
        x, y, _ = generate(model, diffusion, "toutes", m, guidance, seed=seed + k)
        imgs.append(x)
        labels.append(y)
        k += m
    return np.concatenate(imgs), np.concatenate(labels), time.time() - t0


def real_baselines(d, clf, device, n=5000, seed=0):
    """Valeurs de référence obtenues avec de VRAIES images : elles donnent l'échelle des mesures."""
    rng = np.random.default_rng(seed)
    i_tr = rng.choice(len(d["x_train"]), n, replace=False)
    i_te = rng.choice(len(d["x_test"]), min(n, len(d["x_test"])), replace=False)
    _, f_tr = predict(clf, d["x_train"][i_tr], device)
    p_te, f_te = predict(clf, d["x_test"][i_te], device)
    nn_te, _ = nearest_neighbors(d["x_test"][i_te], d["x_train"], device)
    div = intra_class_diversity(d["x_test"][i_te], d["y_test"][i_te])
    return {
        "precision_classifieur_test": float((p_te == d["y_test"][i_te]).mean()),
        "fd_cnn_train_vs_test": frechet_distance(f_tr, f_te),
        "nn_test_vers_train_mediane": float(np.median(nn_te)),
        "nn_test_vers_train_p5": float(np.percentile(nn_te, 5)),
        "diversite_intra_classe_test": float(np.mean(list(div.values()))),
        "_f_test": f_te,
        "_nn_test": nn_te,
    }


def evaluate_samples(imgs, labels, d, clf, base, device):
    """Mesures d'un lot d'images générées, comparées aux références réelles `base`."""
    p, f = predict(clf, imgs, device)
    nn_d, nn_i = nearest_neighbors(imgs, d["x_train"], device)
    div = intra_class_diversity(imgs, labels)
    acc_par_classe = {int(c): float((p[labels == c] == c).mean()) for c in range(10)}
    res = {
        "nb_images": int(len(imgs)),
        "classe_respectee": float((p == labels).mean()),
        "classe_respectee_par_classe": acc_par_classe,
        "fd_cnn_vs_test": frechet_distance(f, base["_f_test"]),
        "nn_train_mediane": float(np.median(nn_d)),
        "nn_train_min": float(nn_d.min()),
        # part d'images générées plus proches du train que 95 % des vraies images de test
        "part_sous_p5_test": float((nn_d < base["nn_test_vers_train_p5"]).mean()),
        "diversite_intra_classe": float(np.mean(list(div.values()))),
        "diversite_par_classe": div,
    }
    return res, nn_d, nn_i


def public(base: dict) -> dict:
    return {k: v for k, v in base.items() if not k.startswith("_")}
