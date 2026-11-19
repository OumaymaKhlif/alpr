"""Évaluation de l'étape 3 sur les 142 images de TEST (jamais vues à l'entraînement).

1. mAP du détecteur sur les découpes de voitures (validation Ultralytics).
2. Bout en bout depuis l'image d'origine (ce qui compte vraiment) :
   image -> voitures -> plaque ; une plaque est trouvée si IoU >= 0.5 avec la vérité terrain.
   Mesures : rappel, IoU moyen, FPS de la cascade complète.
   Remarque : les voitures en arrière-plan ont parfois une plaque non annotée ;
   les « détections en trop » ne sont donc pas toutes de vraies erreurs.
3. Ablation (si le modèle existe) : détection directe sur l'image entière, sans voiture.

Usage : python scripts/eval_plate_detection.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detection.plate_detector import PlateDetector  # noqa: E402
from src.detection.vehicle_detector import rotate_box  # noqa: E402
from src.utils.viz import MUTED, draw_box  # noqa: E402

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"
W = ROOT / "models/weights"
OUT_MET, OUT_FIG = ROOT / "results/metrics", ROOT / "results/figures/plate_detection"


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def summarize(name, df, t_total):
    s = dict(methode=name, rappel_pct=100 * df.found.mean(), plaques_ratees=int((~df.found).sum()),
             iou_moyen=df.iou[df.found].mean(), detections_en_trop=int(df.extra.sum()), fps=len(df) / t_total)
    print(f"  {name:28s} rappel={s['rappel_pct']:5.1f}%  ratées={s['plaques_ratees']}  "
          f"IoU={s['iou_moyen']:.3f}  en_trop={s['detections_en_trop']}  fps={s['fps']:.1f}")
    return s


def eval_cascade(det: PlateDetector, gt: pd.DataFrame):
    det.detect(np.zeros((640, 640, 3), np.uint8))
    rows, t_total = [], 0.0
    for r in gt.itertuples():
        img = cv2.imread(str(DATA / r.split / r.file))
        sync(); t = time.perf_counter()
        res = det.detect(img)
        sync(); t_total += time.perf_counter() - t
        h, w = img.shape[:2]
        g = rotate_box((r.x1, r.y1, r.x2, r.y2), res.vehicles.rotation, w, h)
        ious = [iou(p.box, g) for p in res.plates]
        best = max(ious, default=0.0)
        rows.append(dict(file=r.file, found=best >= 0.5, iou=best, n=len(ious),
                         extra=sum(i < 0.5 for i in ious), plate_h=r.y2 - r.y1))
    return pd.DataFrame(rows), t_total


def eval_direct(weights: Path, gt: pd.DataFrame, imgsz: int):
    """Ablation : YOLO plaque sur l'image entière redressée (mêmes images que la cascade)."""
    model = YOLO(str(weights))
    folder = ROOT / "data/processed/plates_full/images/test"
    rows, t_total = [], 0.0
    for r in gt.itertuples():
        img = cv2.imread(str(folder / f"test_{r.file}"))
        lab = (ROOT / "data/processed/plates_full/labels/test" / f"test_{Path(r.file).stem}.txt").read_text().split()
        h, w = img.shape[:2]
        cx, cy, bw, bh = (float(v) for v in lab[1:])
        g = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        sync(); t = time.perf_counter()
        boxes = model.predict(img, conf=0.25, imgsz=imgsz, verbose=False)[0].boxes.xyxy.tolist()
        sync(); t_total += time.perf_counter() - t
        ious = [iou(b, g) for b in boxes]
        best = max(ious, default=0.0)
        rows.append(dict(file=r.file, found=best >= 0.5, iou=best, n=len(ious),
                         extra=sum(i < 0.5 for i in ious), plate_h=r.y2 - r.y1))
    return pd.DataFrame(rows), t_total


if __name__ == "__main__":
    gt = pd.read_csv(ROOT / "results/metrics/tn_dataset_boxes.csv")
    gt = gt[gt.split == "test"]
    OUT_FIG.mkdir(parents=True, exist_ok=True)

    print("1. mAP sur les découpes de voitures (test)")
    m = YOLO(str(W / "plate_yolo11s_crops_640.pt")).val(
        data=str(ROOT / "data/processed/plates_in_vehicle/data.yaml"), split="test", verbose=False, plots=False)
    print(f"  P={m.box.mp:.3f}  R={m.box.mr:.3f}  mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}")
    pd.DataFrame([dict(P=m.box.mp, R=m.box.mr, mAP50=m.box.map50, mAP50_95=m.box.map)]).round(4).to_csv(
        OUT_MET / "plate_crops_map.csv", index=False)

    print("\n2. Bout en bout (image d'origine -> voiture -> plaque)")
    det = PlateDetector()
    df, t = eval_cascade(det, gt)
    df.to_csv(OUT_MET / "plate_eval_cascade.csv", index=False)
    summaries = [summarize("cascade voiture -> plaque", df, t)]

    for imgsz in (640, 1280):
        wfull = W / f"plate_yolo11s_full_{imgsz}.pt"
        if wfull.exists():
            d2, t2 = eval_direct(wfull, gt, imgsz)
            summaries.append(summarize(f"directe image entière {imgsz}", d2, t2))
    pd.DataFrame(summaries).round(3).to_csv(OUT_MET / "plate_detection_comparison.csv", index=False)

    for f in OUT_FIG.glob("*.jpg"):
        f.unlink()
    for i, r in enumerate(gt.sample(6, random_state=2).itertuples()):
        cv2.imwrite(str(OUT_FIG / f"etapes_{i}.jpg"), det.stages(cv2.imread(str(DATA / r.split / r.file))))
    for r in df[~df.found].itertuples():
        img = cv2.imread(str(DATA / "test" / r.file))
        res = det.detect(img)
        vis = det.draw(res)
        g = gt[gt.file == r.file].iloc[0]
        h, w = img.shape[:2]
        draw_box(vis, rotate_box((g.x1, g.y1, g.x2, g.y2), res.vehicles.rotation, w, h), "vérité", MUTED)
        cv2.imwrite(str(OUT_FIG / f"echec_{r.file}"), vis)
    print(f"\nFigures : {OUT_FIG}")
