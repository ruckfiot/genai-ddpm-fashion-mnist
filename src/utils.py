"""Outils communs : graines, appareil, configuration, grilles d'images, environnement."""
import json
import os
import platform
import random

import numpy as np
import torch
import yaml

CLASSES = [
    "T-shirt/top", "Pantalon", "Pull", "Robe", "Manteau",
    "Sandale", "Chemise", "Basket", "Sac", "Bottine",
]


def set_seed(seed: int) -> None:
    """Fixe toutes les graines pour rendre les runs reproductibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        # TF32 : calculs matriciels plus rapides sur GPU Ampere/Ada (L4), précision suffisante ici
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    return torch.device("cpu")


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """Tenseur dans [-1, 1] (N,1,28,28) -> tableau uint8 (N,28,28)."""
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return x[:, 0].cpu().numpy()


def make_grid(images: np.ndarray, nrow: int, pad: int = 2) -> np.ndarray:
    """Assemble des images uint8 (N,H,W) en une grille (fond blanc)."""
    n, h, w = images.shape
    ncol = int(np.ceil(n / nrow))
    grid = np.full((ncol * (h + pad) + pad, nrow * (w + pad) + pad), 255, dtype=np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, nrow)
        grid[pad + r * (h + pad): pad + r * (h + pad) + h, pad + c * (w + pad): pad + c * (w + pad) + w] = img
    return grid


def env_info() -> dict:
    """Ressources utilisées (exigé par le guide : documenter les ressources)."""
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "plateforme": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "nb_coeurs_cpu": os.cpu_count(),
        "gpu": None,
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["memoire_gpu_go"] = round(p.total_memory / 1024**3, 1)
        info["cuda"] = torch.version.cuda
    return info
