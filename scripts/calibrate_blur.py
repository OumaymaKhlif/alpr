"""Calibre le seuil de flou : netteté des plaques de test, nettes puis floutées.
Usage : python scripts/calibrate_blur.py"""
from __future__ import annotations

import torch  # noqa: F401  # importé en premier (évite l'erreur DLL sous Windows)
import sys  # chemin d'import
from pathlib import Path  # chemins portables

import cv2  # lecture et flou
import pandas as pd  # tableaux de résultats

ROOT = Path(__file__).resolve().parents[1]  # racine du projet
sys.path.insert(0, str(ROOT))  # permet d'importer src/

from src.detection.plate_detector import PlateDetector  # noqa: E402  # détecteur voiture -> plaque
from src.enhancement.quality import check_plate_quality  # noqa: E402  # mesure de netteté

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"  # images
BLURS = {"net": 0.0, "léger": 1.0, "moyen": 2.0, "fort": 3.5}  # flou en pixels À L'ÉCHELLE 64 px de haut

if __name__ == "__main__":
    gt = pd.read_csv(ROOT / "results/metrics/tn_dataset_boxes.csv")  # liste des images
    files = gt[gt.split == "test"].file.tolist()  # images de test seulement
    det = PlateDetector()  # charge les modèles YOLO
    rows = []  # une ligne par plaque et par niveau de flou
    for f in files:
        img = cv2.imread(str(DATA / "test" / f))  # lit l'image
        if img is None:
            continue
        res = det.detect(img)  # détecte voiture + plaque
        if not res.plates:  # aucune plaque : on saute
            continue
        crop = res.plates[0].crop(res.image, pad=0.15)  # même crop que dans le serveur
        for name, k in BLURS.items():  # chaque niveau de flou
            sigma = k * crop.shape[0] / 64  # même flou relatif quelle que soit la taille du crop
            im = cv2.GaussianBlur(crop, (0, 0), sigma) if sigma > 0 else crop  # plaque dégradée ou intacte
            rows.append(dict(file=f, flou=name, netteté=check_plate_quality(im).sharpness))  # mesure
    df = pd.DataFrame(rows)  # tableau complet
    df.to_csv(ROOT / "results/metrics/blur_calibration.csv", index=False)  # sauvegarde
    q = df.groupby("flou")["netteté"].quantile([0.05, 0.25, 0.5, 0.95]).unstack().round(0)  # percentiles par niveau
    print(q.loc[list(BLURS)])  # affiche dans l'ordre net -> fort