"""Convertit les poids EMA en float16 pour les versionner dans le dépôt (13 Mo au lieu de 26 Mo).

Utilisation : python scripts/export_poids.py <dossier checkpoints source> <dossier destination>
La précision float16 suffit pour générer : la génération sur GPU se fait déjà en bfloat16.
"""
import os
import shutil
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
for name in sorted(os.listdir(src)):
    if not os.path.exists(os.path.join(src, name, "model_ema.pt")):
        continue
    os.makedirs(os.path.join(dst, name), exist_ok=True)
    sd = torch.load(os.path.join(src, name, "model_ema.pt"), map_location="cpu")
    torch.save({k: v.half() for k, v in sd.items()}, os.path.join(dst, name, "model_ema.pt"))
    for f in ["config.json", "history.json"]:
        shutil.copy(os.path.join(src, name, f), os.path.join(dst, name, f))
    print(name, "->", os.path.join(dst, name))
