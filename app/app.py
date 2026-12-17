"""Interface web facultative (Gradio) pour générer des vêtements.

Lancement depuis la racine du dépôt :  python app/app.py   (ajouter --share dans Colab)
"""
import argparse
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.sample import generate  # noqa: E402
from src.train import load_trained  # noqa: E402
from src.utils import CLASSES, get_device, make_grid  # noqa: E402

CHOIX = CLASSES + ["Aucune (sans condition)"]


def main():
    import gradio as gr

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="checkpoints/ddpm_cosine")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    model, diffusion, _ = load_trained(a.run, get_device())

    def run(classe, n, w, seed):
        c = "aucune" if classe == CHOIX[-1] else str(CLASSES.index(classe))
        imgs, _, _ = generate(model, diffusion, c, int(n), float(w), int(seed))
        grid = make_grid(imgs, nrow=min(int(n), 8))
        return Image.fromarray(grid).resize((grid.shape[1] * 4, grid.shape[0] * 4), Image.NEAREST)

    demo = gr.Interface(
        fn=run,
        inputs=[gr.Dropdown(CHOIX, value="Basket", label="Classe"),
                gr.Slider(1, 32, value=8, step=1, label="Nombre d'images"),
                gr.Slider(0, 6, value=2, step=0.5, label="Guidage w"),
                gr.Number(value=0, precision=0, label="Graine")],
        outputs=gr.Image(label="Images générées"),
        title="DDPM Fashion-MNIST : générateur de vêtements",
        description="Modèle de diffusion conditionnel entraîné de zéro (projet ESEO IA générative).",
    )
    demo.launch(share=a.share)


if __name__ == "__main__":
    main()
