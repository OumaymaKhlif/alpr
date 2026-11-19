"""Télécharge les datasets du projet dans data/raw/ (aucun compte Kaggle requis
pour les datasets publics via kagglehub).

Usage : python scripts/download_datasets.py
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KAGGLEHUB_CACHE", str(ROOT / "data/raw/kagglehub"))

import kagglehub  # noqa: E402  (doit être importé après KAGGLEHUB_CACHE)

DATASETS = {
    # Tunisian Licensed Plates : 709 images, 1 plaque/image, annotations VOC (classe "LP")
    "tn_plates": "achrafkhazri/labeled-licence-plates-dataset",
}

if __name__ == "__main__":
    for name, handle in DATASETS.items():
        path = kagglehub.dataset_download(handle)
        print(f"{name:12s} -> {path}")
