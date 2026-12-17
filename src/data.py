"""Chargement de Fashion-MNIST depuis Kaggle et découpage train / validation / test.

Dataset Kaggle : https://www.kaggle.com/datasets/zalando-research/fashionmnist (licence MIT).
Deux fichiers CSV : fashion-mnist_train.csv (60 000 lignes) et fashion-mnist_test.csv (10 000),
une colonne `label` puis 784 colonnes de pixels (0-255).

Si Kaggle n'est pas joignable (pas de connexion ou pas d'identifiants), on retombe sur la
copie officielle de Zalando distribuée par torchvision : ce sont les mêmes 70 000 images.
"""
import glob
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

KAGGLE_DATASET = "zalando-research/fashionmnist"


def _from_kaggle():
    import kagglehub
    import pandas as pd

    path = kagglehub.dataset_download(KAGGLE_DATASET)

    def read(name):
        f = glob.glob(os.path.join(path, "**", name), recursive=True)[0]
        df = pd.read_csv(f)
        y = df["label"].to_numpy(np.int64)
        x = df.drop(columns="label").to_numpy(np.uint8).reshape(-1, 28, 28)
        return x, y

    return read("fashion-mnist_train.csv"), read("fashion-mnist_test.csv"), "kaggle"


def _from_torchvision(root):
    from torchvision.datasets import FashionMNIST

    tr = FashionMNIST(root, train=True, download=True)
    te = FashionMNIST(root, train=False, download=True)
    return ((tr.data.numpy(), tr.targets.numpy().astype(np.int64)),
            (te.data.numpy(), te.targets.numpy().astype(np.int64)), "torchvision")


def load_fashion_mnist(data_dir: str = "data", val_size: int = 5000, seed: int = 0) -> dict:
    """Renvoie un dict avec x_train, y_train, x_val, y_val, x_test, y_test (uint8 N×28×28).

    Le jeu de test officiel de Kaggle reste intact (jamais vu à l'entraînement) ; la validation
    est tirée au hasard dans le train, avec une graine fixe, AVANT toute transformation.
    Le résultat est mis en cache dans data_dir/fashion_mnist_split.npz.
    """
    cache = os.path.join(data_dir, "fashion_mnist_split.npz")
    if os.path.exists(cache):
        d = dict(np.load(cache, allow_pickle=False))
        d["source"] = str(d["source"])
        return d

    os.makedirs(data_dir, exist_ok=True)
    try:
        (x_tr, y_tr), (x_te, y_te), source = _from_kaggle()
    except Exception as e:  # pas d'accès Kaggle : même données via torchvision
        print(f"Kaggle indisponible ({type(e).__name__}: {e}) -> copie torchvision")
        (x_tr, y_tr), (x_te, y_te), source = _from_torchvision(data_dir)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x_tr))
    val_idx, tr_idx = perm[:val_size], perm[val_size:]
    d = {
        "x_train": x_tr[tr_idx], "y_train": y_tr[tr_idx],
        "x_val": x_tr[val_idx], "y_val": y_tr[val_idx],
        "x_test": x_te, "y_test": y_te,
        "source": source,
    }
    np.savez_compressed(cache, **d)
    return d


def to_tensor(x: np.ndarray) -> torch.Tensor:
    """uint8 (N,28,28) -> float (N,1,28,28) dans [-1, 1], l'échelle attendue par le DDPM."""
    return torch.from_numpy(x).float().div(127.5).sub(1.0).unsqueeze(1)


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    ds = TensorDataset(to_tensor(x), torch.from_numpy(y))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle, generator=g)
