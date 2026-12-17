"""Processus de diffusion DDPM (Ho et al., 2020) avec classifier-free guidance (Ho & Salimans, 2022).

Processus direct (fixe, sans apprentissage) :
    q(x_t | x_0) = N( sqrt(ᾱ_t) x_0 , (1 - ᾱ_t) I ),   ᾱ_t = Π_{s<=t} (1 - β_s)
Le réseau ε_θ(x_t, t, y) apprend à retrouver le bruit ; perte = || ε - ε_θ ||² (MSE).
Processus inverse : on part de x_T ~ N(0, I) et on débruite pas à pas jusqu'à x_0.
"""
import math

import torch
import torch.nn.functional as F


def make_beta_schedule(kind: str, T: int) -> torch.Tensor:
    """Calendrier de bruit β_1..β_T.

    linear : β croît linéairement de 1e-4 à 0.02 (article DDPM original).
    cosine : ᾱ_t suit un cosinus (Nichol & Dhariwal, 2021) ; détruit l'image plus
             progressivement, ce qui aide surtout les petites images.
    """
    if kind == "linear":
        return torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    if kind == "cosine":
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        abar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        abar = abar / abar[0]
        return (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
    raise ValueError(f"calendrier inconnu : {kind}")


class GaussianDiffusion:
    def __init__(self, schedule: str = "linear", T: int = 1000, device="cpu"):
        self.T = T
        betas = make_beta_schedule(schedule, T)
        alphas = 1 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        f = lambda v: v.float().to(device)
        self.betas = f(betas)
        self.abar = f(abar)
        self.sqrt_abar = f(abar.sqrt())
        self.sqrt_1m_abar = f((1 - abar).sqrt())
        # Moyenne et variance de la loi a posteriori q(x_{t-1} | x_t, x_0)
        post_var = betas * (1 - abar_prev) / (1 - abar)  # β̃_t, nul en t = 0
        self.post_logvar = f(torch.log(torch.cat([post_var[1:2], post_var[1:]])))
        self.post_c0 = f(betas * abar_prev.sqrt() / (1 - abar))
        self.post_ct = f((1 - abar_prev) * alphas.sqrt() / (1 - abar))

    @staticmethod
    def _at(v, t):
        return v[t][:, None, None, None]

    def q_sample(self, x0, t, noise):
        """Bruite directement x_0 jusqu'au pas t (formule fermée, pas de boucle)."""
        return self._at(self.sqrt_abar, t) * x0 + self._at(self.sqrt_1m_abar, t) * noise

    def loss(self, model, x0, y, p_uncond: float = 0.1, generator=None):
        """Perte DDPM simplifiée. Avec la probabilité p_uncond, la classe est remplacée par
        le jeton nul : le même réseau apprend ainsi la version conditionnelle et non conditionnelle."""
        n = x0.shape[0]
        t = torch.randint(0, self.T, (n,), device=x0.device, generator=generator)
        noise = torch.randn(x0.shape, device=x0.device, generator=generator)
        drop = torch.rand(n, device=x0.device, generator=generator) < p_uncond
        y = torch.where(drop, torch.full_like(y, model.num_classes), y)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t, y), noise)

    def predict_eps(self, model, x, t, y, guidance: float):
        """ε guidé : ε_nul + w (ε_classe - ε_nul). w = 1 : conditionnel pur ; w > 1 : on
        pousse plus fort vers la classe (images plus typiques, moins variées)."""
        null = torch.full_like(y, model.num_classes)
        # bfloat16 sur GPU : génération ~2x plus rapide (1 000 passages du réseau par image)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
            if guidance == 1.0:
                return model(x, t, y).float()
            if guidance == 0.0:
                return model(x, t, null).float()
            eps = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null])).float()
        e_c, e_u = eps.chunk(2)
        return e_u + guidance * (e_c - e_u)

    @torch.no_grad()
    def sample(self, model, y, guidance: float = 2.0, generator=None, keep_steps=(), progress=False):
        """Échantillonnage ancestral DDPM en T pas.

        y : classes voulues (N,) ; mettre model.num_classes pour un échantillon sans condition.
        keep_steps : pas t pour lesquels on garde x_t (visualisation du débruitage).
        Renvoie (x_0, {t: x_t}).
        """
        device = y.device
        x = torch.randn((len(y), 1, 28, 28), device=device, generator=generator)
        kept = {}
        steps = range(self.T - 1, -1, -1)
        if progress:
            from tqdm.auto import tqdm
            steps = tqdm(steps, desc="échantillonnage")
        for i in steps:
            t = torch.full((len(y),), i, device=device, dtype=torch.long)
            eps = self.predict_eps(model, x, t, y, guidance)
            # x_0 estimé à partir de ε, borné à [-1, 1] pour stabiliser
            x0 = ((x - self._at(self.sqrt_1m_abar, t) * eps) / self._at(self.sqrt_abar, t)).clamp(-1, 1)
            mean = self._at(self.post_c0, t) * x0 + self._at(self.post_ct, t) * x
            if i > 0:
                z = torch.randn(x.shape, device=device, generator=generator)
                x = mean + (0.5 * self._at(self.post_logvar, t)).exp() * z
            else:
                x = mean
            if i in keep_steps:
                kept[i] = x.detach().cpu()
        return x, kept
