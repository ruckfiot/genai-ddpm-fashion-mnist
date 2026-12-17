#!/usr/bin/env bash
# Exécute les notebooks 02 à 04 sans surveillance dans une session Colab où le Drive est déjà monté
# (par exemple après avoir lancé le notebook 01). Les sorties sont gardées sur le Drive.
# Utilisation : bash scripts/colab_run_all.sh [notebooks...]   (par défaut : 02_entrainement 03_evaluation 04_demo)
set -euo pipefail
W=/content/drive/MyDrive/GenAI_DDPM
R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$W"/{data,runs,results,checkpoints,eval,executes}
cd "$R"
# Les dossiers de travail du dépôt pointent vers le Drive (persistance en cas de déconnexion)
for d in data runs results checkpoints eval; do rm -rf "$d"; ln -s "$W/$d" "$d"; done
NBS=("$@"); [ ${#NBS[@]} -eq 0 ] && NBS=(02_entrainement 03_evaluation 04_demo)
for nb in "${NBS[@]}"; do
  echo "=== $nb : début $(date)"
  # dans un noyau lancé par nbconvert, le Drive ne peut pas être monté : on force le mode « local »
  sed 's/EN_COLAB = \\"google.colab\\" in sys.modules/EN_COLAB = False/' "notebooks/$nb.ipynb" > "notebooks/_run_$nb.ipynb"
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output "$W/executes/$nb.ipynb" "notebooks/_run_$nb.ipynb"
  rm -f "notebooks/_run_$nb.ipynb"
  echo "=== $nb : fin $(date)"
done
echo "TOUT_FINI"
