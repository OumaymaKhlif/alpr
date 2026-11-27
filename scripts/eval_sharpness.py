"""Évaluation de la phase 5 : floute les plaques de test, applique la netteté, compare.
Usage : python scripts/eval_sharpness.py"""
from __future__ import annotations

import sys  # pour modifier le chemin d'import
from pathlib import Path  # chemins portables
import torch
import cv2  # lecture / traitement d'image
import pandas as pd  # tableaux de résultats

ROOT = Path(__file__).resolve().parents[1]  # racine du projet
sys.path.insert(0, str(ROOT))  # permet d'importer src/

from src.detection.plate_detector import PlateDetector  # noqa: E402  # détecteur voiture -> plaque
from src.enhancement.sharpen import sharpen_plate  # noqa: E402  # notre module de netteté
from src.utils.viz import side_by_side  # noqa: E402  # planche de comparaison

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"  # images
OUT_MET, OUT_FIG = ROOT / "results/metrics", ROOT / "results/figures/sharpness"  # dossiers de sortie
BLURS = {"léger": 1.0, "moyen": 2.0, "fort": 3.5}  # intensité du flou ajouté (sigma, en pixels)

if __name__ == "__main__":
    OUT_FIG.mkdir(parents=True, exist_ok=True)  # crée le dossier des figures
    gt = pd.read_csv(OUT_MET / "tn_dataset_boxes.csv")  # liste des images du dataset
    files = gt[gt.split == "test"].file.tolist()  # on garde les images de test seulement
    det = PlateDetector()  # charge les modèles YOLO
    rows = []  # résultats par plaque
    for k, f in enumerate(files):
        img = cv2.imread(str(DATA / "test" / f))  # lit l'image brute
        if img is None:  # fichier illisible : on saute
            continue
        res = det.detect(img)  # détecte voiture + plaque
        if not res.plates:  # aucune plaque trouvée : on saute
            continue
        crop = res.plates[0].crop(res.image, pad=0.15)  # découpe la 1re plaque avec une petite marge
        for name, sigma in BLURS.items():  # 3 niveaux de flou
            blurred = cv2.GaussianBlur(crop, (0, 0), sigma)  # plaque dégradée artificiellement
            r = sharpen_plate(blurred, force=True)  # netteté forcée pour mesurer son effet
            rows.append(dict(file=f, flou=name, avant=r.before, apres=r.after,
                             gain=r.after / max(r.before, 1e-6)))  # gain = facteur d'amélioration
            if k < 5:  # on garde quelques planches pour le contrôle visuel
                cv2.imwrite(str(OUT_FIG / f"{Path(f).stem}_{name}.jpg"),
                            side_by_side([blurred, r.image], ["Floue", "Après netteté"]))
    df = pd.DataFrame(rows)  # tableau complet
    df.to_csv(OUT_MET / "sharpness_details.csv", index=False)  # détail par plaque
    summary = df.groupby("flou")[["avant", "apres", "gain"]].mean().round(2)  # moyenne par niveau de flou
    summary.to_csv(OUT_MET / "sharpness_summary.csv")  # résumé pour le rapport
    print(summary)  # affiche le résumé