"""Entraînement du DDPM.

Utilisation :  python -m src.train --config configs/cosine.yaml [--out runs] [--epochs N]

Sorties dans <out>/<nom de la config>/ :
  model_ema.pt      poids EMA (moyenne glissante) utilisés pour générer
  history.json      perte train / validation par époque, temps, ressources
  config.json       configuration exacte utilisée (dont la graine)
  samples_epXX.png  grille d'échantillons au fil de l'entraînement
"""
import argparse
import copy
import os
import time

import numpy as np
import torch
from PIL import Image

from .data import load_fashion_mnist, make_loader
from .diffusion import GaussianDiffusion
from .unet import UNet, count_parameters
from .utils import env_info, get_device, load_config, make_grid, save_json, set_seed, to_uint8


def build_model(cfg: dict) -> UNet:
    return UNet(base_channels=cfg["base_channels"], channel_mults=tuple(cfg["channel_mults"]),
                num_res_blocks=cfg["num_res_blocks"], dropout=cfg["dropout"])


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1 - decay)


@torch.no_grad()
def validation_loss(model, diffusion, loader, device, seed=1234):
    """Perte sur la validation avec t et bruit tirés d'une graine fixe : comparable d'une époque à l'autre."""
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    tot, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        tot += diffusion.loss(model, x, y, p_uncond=0.0, generator=g).item() * len(x)
        n += len(x)
    model.train()
    return tot / n


def train(cfg: dict, out_root: str = "runs", data_dir: str = "data", max_steps=None) -> dict:
    """Entraîne un modèle selon cfg. max_steps sert seulement aux tests rapides."""
    max_steps = max_steps or cfg.get("max_steps")  # uniquement pour les tests rapides
    set_seed(cfg["seed"])
    device = get_device()
    out = os.path.join(out_root, cfg["name"])
    os.makedirs(out, exist_ok=True)

    d = load_fashion_mnist(data_dir, val_size=cfg["val_size"], seed=cfg["seed"])
    train_loader = make_loader(d["x_train"], d["y_train"], cfg["batch_size"], shuffle=True, seed=cfg["seed"])
    val_loader = make_loader(d["x_val"], d["y_val"], 500, shuffle=False)

    model = build_model(cfg).to(device)
    ema = copy.deepcopy(model).eval()
    diffusion = GaussianDiffusion(cfg["schedule"], cfg["T"], device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0)
    total_steps = cfg["epochs"] * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["warmup_steps"]))
    use_amp = device.type == "cuda"  # bfloat16 sur GPU : ~2x plus rapide, sans GradScaler

    save_json(cfg, os.path.join(out, "config.json"))
    hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_loss_ema": [], "temps_s": []}
    fixed_y = torch.arange(10, device=device).repeat_interleave(8)  # 8 échantillons par classe
    step, t0 = 0, time.time()
    print(f"{cfg['name']} : {count_parameters(model)/1e6:.2f} M paramètres, {total_steps} pas, appareil {device}")

    for epoch in range(1, cfg["epochs"] + 1):
        losses = []
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = diffusion.loss(model, x, y, p_uncond=cfg["p_uncond"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema_update(ema, model, cfg["ema_decay"] if step > cfg["warmup_steps"] else 0.0)
            losses.append(loss.item())
            step += 1
            if max_steps and step >= max_steps:
                break

        hist["epoch"].append(epoch)
        hist["train_loss"].append(float(np.mean(losses)))
        hist["val_loss"].append(validation_loss(model, diffusion, val_loader, device))
        hist["val_loss_ema"].append(validation_loss(ema, diffusion, val_loader, device))
        hist["temps_s"].append(round(time.time() - t0, 1))
        print(f"époque {epoch:3d} | train {hist['train_loss'][-1]:.4f} | val {hist['val_loss'][-1]:.4f} "
              f"| val EMA {hist['val_loss_ema'][-1]:.4f} | {hist['temps_s'][-1]:.0f} s")

        last = epoch == cfg["epochs"] or (max_steps and step >= max_steps)
        if epoch % cfg["sample_every"] == 0 or last:
            g = torch.Generator(device=device).manual_seed(0)
            xs, _ = diffusion.sample(ema, fixed_y, guidance=cfg["guidance"], generator=g)
            Image.fromarray(make_grid(to_uint8(xs), nrow=8)).save(os.path.join(out, f"samples_ep{epoch:02d}.png"))
            torch.save(ema.state_dict(), os.path.join(out, "model_ema.pt"))
        if last:
            break

    hist.update({
        "nb_parametres": count_parameters(model),
        "nb_pas": step,
        "temps_total_min": round((time.time() - t0) / 60, 1),
        "memoire_gpu_max_go": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if use_amp else None,
        "environnement": env_info(),
        "source_donnees": d["source"],
    })
    save_json(hist, os.path.join(out, "history.json"))
    return hist


def load_trained(run_dir: str, device=None):
    """Recharge (modèle EMA, diffusion, config) depuis un dossier de run."""
    import json
    device = device or get_device()
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model_ema.pt"), map_location=device))
    model.eval()
    return model, GaussianDiffusion(cfg["schedule"], cfg["T"], device), cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-steps", type=int, help="test rapide uniquement")
    a = ap.parse_args()
    c = load_config(a.config)
    if a.epochs:
        c["epochs"] = a.epochs
    train(c, a.out, a.data, a.max_steps)
