"""U-Net conditionnel qui prédit le bruit ε ajouté à une image x_t.

Entrées : image bruitée x_t (N,1,28,28), pas de temps t (N,), classe y (N,).
La classe 10 est un « jeton nul » qui signifie « sans condition » : c'est ce qui permet le
classifier-free guidance (un seul réseau appris à la fois avec et sans la classe).

Résolutions : 28×28 -> 14×14 -> 7×7, avec self-attention au niveau 7×7 et au milieu.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Encodage sinusoïdal du pas de temps (comme les positions d'un Transformer)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, dropout):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]  # injection du temps et de la classe
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Self-attention multi-têtes sur les positions de la carte de caractéristiques."""

    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        self.heads = heads

    def forward(self, x):
        n, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(n, 3, self.heads, c // self.heads, h * w).unbind(1)
        out = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        out = out.transpose(-1, -2).reshape(n, c, h, w)
        return x + self.proj(out)


class UNet(nn.Module):
    def __init__(self, base_channels=64, channel_mults=(1, 2, 2), num_res_blocks=2,
                 num_classes=10, dropout=0.1, attn_levels=(2,)):
        super().__init__()
        self.num_classes = num_classes
        emb_dim = base_channels * 4
        self.base = base_channels
        self.time_mlp = nn.Sequential(nn.Linear(base_channels, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim)  # +1 : jeton « sans condition »

        self.inp = nn.Conv2d(1, base_channels, 3, padding=1)
        self.down = nn.ModuleList()
        chs, ch = [base_channels], base_channels
        for lvl, m in enumerate(channel_mults):
            for _ in range(num_res_blocks):
                blk = nn.ModuleList([ResBlock(ch, base_channels * m, emb_dim, dropout)])
                ch = base_channels * m
                if lvl in attn_levels:
                    blk.append(AttnBlock(ch))
                self.down.append(blk)
                chs.append(ch)
            if lvl < len(channel_mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(ch, ch, 3, stride=2, padding=1)]))
                chs.append(ch)

        self.mid1 = ResBlock(ch, ch, emb_dim, dropout)
        self.mid_attn = AttnBlock(ch)
        self.mid2 = ResBlock(ch, ch, emb_dim, dropout)

        self.up = nn.ModuleList()
        for lvl, m in reversed(list(enumerate(channel_mults))):
            for _ in range(num_res_blocks + 1):
                blk = nn.ModuleList([ResBlock(ch + chs.pop(), base_channels * m, emb_dim, dropout)])
                ch = base_channels * m
                if lvl in attn_levels:
                    blk.append(AttnBlock(ch))
                self.up.append(blk)
            if lvl > 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"),
                                              nn.Conv2d(ch, ch, 3, padding=1)]))

        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, x, t, y):
        emb = self.time_mlp(timestep_embedding(t, self.base)) + self.class_emb(y)
        h = self.inp(x)
        skips = [h]
        for blk in self.down:
            if isinstance(blk[0], ResBlock):
                h = blk[0](h, emb)
                for extra in blk[1:]:
                    h = extra(h)
            else:  # sous-échantillonnage
                h = blk[0](h)
            skips.append(h)

        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)

        for blk in self.up:
            if isinstance(blk[0], ResBlock):
                h = blk[0](torch.cat([h, skips.pop()], dim=1), emb)
                for extra in blk[1:]:
                    h = extra(h)
            else:  # sur-échantillonnage
                h = blk[1](blk[0](h))
        return self.out(h)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
