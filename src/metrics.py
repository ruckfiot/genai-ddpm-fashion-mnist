"""Mesures quantitatives des images générées.

1. Distance de Fréchet dans l'espace du classifieur (« FD-CNN ») : compare moyenne et covariance
   des caractéristiques des images générées et réelles. Plus bas = distributions plus proches.
   Limite : dépend du classifieur choisi, valeur absolue non comparable au FID publié.
2. Distance au plus proche voisin du train (pixels) : détecte la copie. On la compare à la même
   distance calculée pour les images RÉELLES du test (jamais vues) : si les images générées étaient
   nettement plus proches du train que les vraies images inédites, le modèle recopierait.
3. Diversité intra-classe : distance moyenne entre paires d'images d'une même classe.
"""
import numpy as np
import torch


def frechet_distance(f1: np.ndarray, f2: np.ndarray) -> float:
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    # Tr( (S1 S2)^½ ) calculé de façon stable via des matrices symétriques
    w, v = np.linalg.eigh(s1)
    r1 = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    tr_covmean = np.sqrt(np.clip(np.linalg.eigvalsh(r1 @ s2 @ r1), 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_covmean)


def _flat(x_uint8, device):
    return torch.from_numpy(x_uint8.reshape(len(x_uint8), -1)).float().div(255).to(device)


@torch.no_grad()
def nearest_neighbors(queries: np.ndarray, reference: np.ndarray, device="cpu", batch=500):
    """Pour chaque image de queries : (distance L2 au plus proche voisin, indice) dans reference.
    Pixels ramenés dans [0, 1] ; distance max théorique = 28."""
    ref = _flat(reference, device)
    dists, idx = [], []
    for i in range(0, len(queries), batch):
        d = torch.cdist(_flat(queries[i:i + batch], device), ref)
        m, j = d.min(1)
        dists.append(m.cpu())
        idx.append(j.cpu())
    return torch.cat(dists).numpy(), torch.cat(idx).numpy()


@torch.no_grad()
def intra_class_diversity(x_uint8: np.ndarray, labels: np.ndarray, max_per_class=500, seed=0) -> dict:
    """Distance L2 moyenne entre paires d'images de la même classe (pixels dans [0, 1])."""
    rng = np.random.default_rng(seed)
    out = {}
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        idx = rng.choice(idx, min(len(idx), max_per_class), replace=False)
        f = _flat(x_uint8[idx], "cpu")
        d = torch.cdist(f, f)
        n = len(idx)
        out[int(c)] = float(d.sum() / (n * (n - 1)))
    return out
