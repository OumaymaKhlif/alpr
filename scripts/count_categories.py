"""Part des plaques de test pour lesquelles une catégorie est lue : 1 variante de l'image contre 4.
Usage : python scripts/count_categories.py"""
from __future__ import annotations

import torch  # noqa: F401  # importé en premier (évite l'erreur DLL sous Windows)
import sys  # chemin d'import
from collections import Counter  # comptage des catégories
from pathlib import Path  # chemins portables

import cv2  # lecture d'image
import pandas as pd  # lecture des CSV

ROOT = Path(__file__).resolve().parents[1]  # racine du projet
sys.path.insert(0, str(ROOT))  # permet d'importer src/

from src.detection.plate_detector import PlateDetector  # noqa: E402  # détecteur voiture -> plaque
from src.ocr.category import read_category  # noqa: E402  # lecture de la catégorie
from src.plate_preprocessing.rectify import rectify  # noqa: E402  # plaque redressée

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"  # images

if __name__ == "__main__":
    gt = pd.read_csv(ROOT / "results/metrics/ocr_ground_truth.csv", dtype=str).fillna("")  # plaques de test annotées
    files = gt[gt.truth != ""].file.tolist()
    det = PlateDetector()  # détecteur
    plates = []  # plaques redressées
    for f in files:
        res = det.detect(cv2.imread(str(DATA / "test" / f)))
        if res.plates:
            plates.append(rectify(res.plates[0].crop(res.image, pad=0.15)).warped)
    for n in (1, 4):  # 1 variante (méthode précédente) puis 4 variantes
        found = [read_category(p, n_variants=n) for p in plates]
        c = Counter(m[0] if m else "non lue" for m in found)
        print(f"{n} variante(s) : catégorie lue pour {sum(m is not None for m in found)}/{len(plates)} plaques", dict(c))