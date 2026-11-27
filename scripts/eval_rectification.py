"""Évaluation de l'étape 4 (redressement + prétraitement) sur les 142 images de test.

Les plaques sont celles trouvées par le vrai pipeline (voiture -> plaque), puis redressées.
Il n'existe pas de vérité terrain pour les coins : on mesure
  - le taux de plaques où un quadrilatère plausible est trouvé ;
  - l'inclinaison des lignes de texte avant / après (doit tendre vers 0°) ;
et on produit des planches pour un contrôle visuel (compté à la main, voir rapport).
La vraie mesure viendra avec l'OCR : taux de lecture avec / sans redressement.

Usage : python scripts/eval_rectification.py
"""
from __future__ import annotations

import sys
from pathlib import Path
import torch
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detection.plate_detector import PlateDetector  # noqa: E402
from src.plate_preprocessing.rectify import draw_quad, rectify  # noqa: E402
from src.utils.viz import PAPER, side_by_side  # noqa: E402

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"
OUT_MET, OUT_FIG = ROOT / "results/metrics", ROOT / "results/figures/rectification"
PAD = 0.15


def text_angle(gray: np.ndarray) -> float:
    """Inclinaison (degrés) de la ligne de caractères : rectangle orienté des pixels clairs."""
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (b > 0).mean() > 0.5:
        b = 255 - b
    pts = cv2.findNonZero(b)
    if pts is None or len(pts) < 20:
        return np.nan
    (_, _), (w, h), a = cv2.minAreaRect(pts)
    a = a - 90 if w < h else a
    return float(abs(((a + 45) % 90) - 45))


def fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Image réduite pour tenir dans une case w x h (sans la couper), centrée sur fond clair."""
    s = min(w / img.shape[1], h / img.shape[0])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    out = np.full((h, w, 3), PAPER, np.uint8)
    y, x = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


if __name__ == "__main__":
    gt = pd.read_csv(ROOT / "results/metrics/tn_dataset_boxes.csv")
    gt = gt[gt.split == "test"]
    det = PlateDetector()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    for f in OUT_FIG.glob("*.jpg"):
        f.unlink()

    rows, tiles = [], []
    for r in gt.itertuples():
        res = det.detect(cv2.imread(str(DATA / "test" / r.file)))
        for p in res.plates[:1]:
            crop = p.crop(res.image, pad=PAD)
            rr = rectify(crop)
            g0 = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            rows.append(dict(file=r.file, methode=rr.method, score=rr.score,
                             angle_avant=text_angle(g0), angle_apres=text_angle(rr.gray),
                             largeur_px=p.box[2] - p.box[0]))
            tiles.append((r.file, crop, rr))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_MET / "rectification_details.csv", index=False)
    ok = df[df.methode == "coins"]
    summary = dict(plaques=len(df), coins_trouves_pct=100 * len(ok) / len(df),
                   rotation_seule_pct=100 * (df.methode == "rotation").mean(),
                   aucun_pct=100 * (df.methode == "aucun").mean(),
                   angle_moyen_avant=df.angle_avant.mean(), angle_moyen_apres=df.angle_apres.mean(),
                   angle_avant_redressees=ok.angle_avant.mean(), angle_apres_redressees=ok.angle_apres.mean())
    pd.DataFrame([summary]).round(2).to_csv(OUT_MET / "rectification_summary.csv", index=False)
    for k, v in summary.items():
        print(f"{k:26s} {v:.2f}" if isinstance(v, float) else f"{k:26s} {v}")

    # Planches : découpe + coins | redressée | binarisée
    for i, (name, crop, rr) in enumerate(tiles[:6]):
        cv2.imwrite(str(OUT_FIG / f"etape4_{i}.jpg"), side_by_side(
            [draw_quad(crop, rr.quad), rr.warped, rr.binary],
            ["Plaque détectée + 4 coins", f"Redressée ({rr.method})", "Prétraitée (binarisée)"], height=160))
    # Mosaïque de contrôle visuel de toutes les plaques (pour compter les réussites à la main)
    lines = []
    for name, crop, rr in tiles:
        tag = np.full((96, 70, 3), PAPER, np.uint8)
        cv2.putText(tag, rr.method, (4, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
        lines.append(np.hstack([tag, fit(draw_quad(crop, rr.quad), 260, 96), fit(rr.warped, 360, 96)]))
    for k in range(0, len(lines), 24):
        chunk = lines[k:k + 24]
        while len(chunk) % 2:
            chunk.append(np.full_like(lines[0], 245))
        grid = np.vstack([np.hstack([chunk[j], chunk[j + 1]]) for j in range(0, len(chunk), 2)])
        cv2.imwrite(str(OUT_FIG / f"controle_{k // 24}.jpg"), grid)
    print(f"Figures : {OUT_FIG}")
