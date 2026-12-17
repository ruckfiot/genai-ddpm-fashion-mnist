"""Génère de nouvelles images en ligne de commande.

Exemples :
  python -m src.sample --run checkpoints/ddpm_cosine --classe Basket --n 16
  python -m src.sample --run checkpoints/ddpm_cosine --classe toutes --n 8 --guidance 3 --seed 7
  python -m src.sample --run checkpoints/ddpm_cosine --classe aucune --n 16   # sans condition
"""
import argparse
import os

import torch
from PIL import Image

from .train import load_trained
from .utils import CLASSES, get_device, make_grid, set_seed, to_uint8


def class_labels(classe: str, n: int, num_classes: int = 10) -> torch.Tensor:
    if classe == "toutes":
        return torch.arange(num_classes).repeat_interleave(n)
    if classe == "aucune":
        return torch.full((n,), num_classes)
    c = int(classe) if classe.isdigit() else [k.lower() for k in CLASSES].index(classe.lower())
    return torch.full((n,), c)


def generate(model, diffusion, classe="toutes", n=8, guidance=2.0, seed=0, keep_steps=(), progress=False):
    device = next(model.parameters()).device
    set_seed(seed)
    y = class_labels(classe, n, model.num_classes).to(device)
    g = torch.Generator(device=device).manual_seed(seed)
    x, kept = diffusion.sample(model, y, guidance=guidance, generator=g, keep_steps=keep_steps, progress=progress)
    return to_uint8(x), y.cpu().numpy(), kept


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="checkpoints/ddpm_cosine")
    ap.add_argument("--classe", default="toutes", help="nom (ex. Basket), indice 0-9, 'toutes' ou 'aucune'")
    ap.add_argument("--n", type=int, default=8, help="images par classe")
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/generation.png")
    a = ap.parse_args()
    model, diffusion, _ = load_trained(a.run, get_device())
    imgs, _, _ = generate(model, diffusion, a.classe, a.n, a.guidance, a.seed, progress=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    grid = make_grid(imgs, nrow=a.n if a.classe == "toutes" else min(a.n, 8))
    Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save(a.out)
    print(f"{len(imgs)} images enregistrées dans {a.out}")
