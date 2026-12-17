"""Petit CNN classifieur de Fashion-MNIST, utilisé UNIQUEMENT pour évaluer les images générées :
- la classe reconnue correspond-elle à la classe demandée ?
- ses caractéristiques internes (avant-dernière couche) servent à une distance de Fréchet,
  équivalent « maison » du FID (le FID standard utilise Inception, entraîné sur ImageNet,
  peu pertinent pour des vêtements 28×28 en niveaux de gris).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import make_loader


class SmallCNN(nn.Module):
    def __init__(self, feat_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, feat_dim), nn.ReLU(),
        )
        self.head = nn.Linear(feat_dim, 10)

    def features(self, x):
        return self.conv(x)

    def forward(self, x):
        return self.head(self.features(x))


def train_classifier(d: dict, device, epochs=8, seed=0):
    """Entraîne sur le train, renvoie le modèle et sa précision sur le test officiel."""
    torch.manual_seed(seed)
    clf = SmallCNN().to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    loader = make_loader(d["x_train"], d["y_train"], 256, shuffle=True, seed=seed)
    for ep in range(epochs):
        clf.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            # légère augmentation (décalage) pour être robuste aux petites imperfections
            if torch.rand(1).item() < 0.5:
                x = torch.roll(x, shifts=(int(torch.randint(-2, 3, (1,))), int(torch.randint(-2, 3, (1,)))), dims=(2, 3))
            loss = F.cross_entropy(clf(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    acc = accuracy(clf, d["x_test"], d["y_test"], device)
    return clf.eval(), acc


@torch.no_grad()
def predict(clf, x_uint8, device, batch=1000):
    """Renvoie (classes prédites, caractéristiques) pour des images uint8 (N,28,28)."""
    from .data import to_tensor
    clf.eval()
    preds, feats = [], []
    for i in range(0, len(x_uint8), batch):
        x = to_tensor(x_uint8[i:i + batch]).to(device)
        f = clf.features(x)
        preds.append(clf.head(f).argmax(1).cpu())
        feats.append(f.cpu())
    return torch.cat(preds).numpy(), torch.cat(feats).numpy()


def accuracy(clf, x, y, device):
    p, _ = predict(clf, x, device)
    return float((p == y).mean())
