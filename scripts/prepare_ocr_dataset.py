"""Prépare le dataset de fine-tuning EasyOCR : plaques redressées + labels.csv (format du trainer EasyOCR).
Usage : python scripts/prepare_ocr_dataset.py   (après annotate_ocr_gt.py train)"""

# lit les annotations manuelles des plaques d’entraînement ;
# détecte et redresse chaque plaque ;
# crée des versions artificiellement dégradées pour aider le modèle à gérer le flou, la luminosité et le bruit ;
# sépare les données en entraînement et validation ;
# enregistre les images et leurs textes corrects dans des fichiers labels.csv.

from __future__ import annotations

import torch  # noqa: F401  # importé en premier (évite l'erreur DLL sous Windows)
import sys  # chemin d'import
from pathlib import Path  # chemins portables

import cv2  # lecture et écriture d'images
import numpy as np  # bruit aléatoire
import pandas as pd  # écriture des labels.csv

ROOT = Path(__file__).resolve().parents[1]  # racine du projet
sys.path.insert(0, str(ROOT))  # permet d'importer src/

from src.detection.plate_detector import PlateDetector  # noqa: E402  # détecteur voiture -> plaque
from src.plate_preprocessing.rectify import rectify  # noqa: E402  # plaque redressée (même entrée que l'OCR)

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"  # images
OUT = ROOT / "data/ocr_train/all_data"  # dossier lu par le trainer EasyOCR
N_AUG = 6  # variantes dégradées créées par plaque d'entraînement
VAL_FRAC = 0.15  # part des plaques réservée à la validation


def degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Dégrade une plaque (basse résolution, flou, luminosité, contraste, bruit) pour enrichir l'entraînement."""
    out = img.copy()  # on ne touche pas à l'original
    if rng.random() < 0.5:  # basse résolution dans 50 % des cas : on réduit puis on réagrandit la plaque
        h, w = out.shape[:2]
        small = cv2.resize(out, None, fx=(f := rng.uniform(0.3, 0.7)), fy=f, interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.7:  # flou dans 70 % des cas
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 2.0))
    out = cv2.convertScaleAbs(out, alpha=rng.uniform(0.6, 1.3), beta=rng.uniform(-40, 30))  # contraste et luminosité
    if rng.random() < 0.5:  # bruit dans 50 % des cas
        out = np.clip(out.astype(np.float32) + rng.normal(0, rng.uniform(2, 10), out.shape), 0, 255).astype(np.uint8)
    return out

if __name__ == "__main__":
    gt = pd.read_csv(ROOT / "results/metrics/ocr_ground_truth_train.csv", dtype=str).fillna("")  # annotations train
    gt = gt[gt.truth != ""]  # on écarte les plaques illisibles
    gt = gt.assign(num=gt.file.map(lambda f: int(Path(f).stem))).sort_values("num")  # ordre numérique
    n_val = int(len(gt) * VAL_FRAC)  # taille de la validation
    split = {f: "en_val" for f in gt.file.iloc[-n_val:]}  # dernières images = validation (voitures jamais vues)
    split.update({f: "en_train_filtered" for f in gt.file.iloc[:-n_val]})  # le reste = entraînement
    for d in ("en_val", "en_train_filtered"):
        (OUT / d).mkdir(parents=True, exist_ok=True)  # crée les dossiers
    rng = np.random.default_rng(0)  # graine fixe : résultat reproductible
    det = PlateDetector()  # charge les modèles YOLO
    rows = {"en_val": [], "en_train_filtered": []}  # lignes des deux labels.csv
    for f, truth in zip(gt.file, gt.truth):
        img = cv2.imread(str(DATA / "train" / f))  # lit l'image
        res = det.detect(img)  # même détection que pour l'annotation
        if not res.plates:
            continue
        plate = rectify(res.plates[0].crop(res.image, pad=0.15)).warped  # plaque redressée, comme à l'inférence
        d = split[f]  # jeu de destination
        variants = [plate] if d == "en_val" else [plate] + [degrade(plate, rng) for _ in range(N_AUG)]  # augmentation : train seulement
        for k, im in enumerate(variants):
            name = f"{Path(f).stem}_{k}.png"  # nom de l'image
            cv2.imwrite(str(OUT / d / name), im)  # enregistre l'image
            rows[d].append(dict(filename=name, words=truth))  # étiquette : chiffres de la plaque
    for d, r in rows.items():
        pd.DataFrame(r).to_csv(OUT / d / "labels.csv", index=False)  # labels.csv attendu par le trainer
        print(d, len(r), "images")