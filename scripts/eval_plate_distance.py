"""Ablation cascade vs détection directe quand les plaques deviennent PETITES.

Le dataset ne contient qu'une grosse voiture par photo : la cascade n'y apporte rien.
On simule une caméra large (type caméra de rue 4K) en assemblant les images de test
en mosaïques k x k (k = 1..4). Chaque vignette fait 960x720, donc la mosaïque 4x4
fait 3840x2880 avec 16 voitures. Toutes les plaques restent annotées : rappel ET
précision sont mesurables.

  directe 640 / 1280 : YOLO plaque sur toute la mosaïque (réduite à 640 ou 1280)
  cascade            : YOLO voiture sur la mosaïque, puis YOLO plaque sur chaque
                       voiture découpée à PLEINE résolution

Usage : python scripts/eval_plate_distance.py
"""
from __future__ import annotations

import random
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
from src.detection.vehicle_detector import VehicleDetector  # noqa: E402
from src.utils.viz import ACCENT, MUTED, draw_box  # noqa: E402

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"
W = ROOT / "models/weights"
OUT_MET, OUT_FIG = ROOT / "results/metrics", ROOT / "results/figures/plate_detection"
TW, TH = 960, 720


def letterbox(img, box):
    s = min(TW / img.shape[1], TH / img.shape[0])
    r = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    canvas = np.full((TH, TW, 3), 114, np.uint8)
    ox, oy = (TW - r.shape[1]) // 2, (TH - r.shape[0]) // 2
    canvas[oy:oy + r.shape[0], ox:ox + r.shape[1]] = r
    return canvas, tuple(int(v * s) + o for v, o in zip(box, (ox, oy, ox, oy)))


def mosaic(items, k):
    rows, boxes = [], []
    for y in range(k):
        row = []
        for x in range(k):
            tile, b = letterbox(*items[y * k + x])
            row.append(tile)
            boxes.append((b[0] + x * TW, b[1] + y * TH, b[2] + x * TW, b[3] + y * TH))
        rows.append(np.hstack(row))
    return np.vstack(rows), boxes


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def match(preds, gts, thr=0.5):
    """Appariement glouton par IoU décroissant -> vrais positifs."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)), reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); tp += 1
    return tp


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


if __name__ == "__main__":
    gt = pd.read_csv(ROOT / "results/metrics/tn_dataset_boxes.csv")
    rot = pd.read_csv(ROOT / "results/metrics/vehicle_eval_final.csv")
    rotated = set(rot[(rot.split == "test") & (rot.rotation != 0)].file)
    gt = gt[(gt.split == "test") & ~gt.file.isin(rotated)]  # images couchées exclues (hors sujet ici)
    items = [(cv2.imread(str(DATA / "test" / r.file)), (r.x1, r.y1, r.x2, r.y2)) for r in gt.itertuples()]
    random.Random(0).shuffle(items)

    # Dans une scène large, une voiture peut ne pas contenir de plaque : on garde 1 plaque par voiture.
    cascade = PlateDetector(vehicle_detector=VehicleDetector("yolo11s.pt", auto_orient=False))
    direct = {640: YOLO(str(W / "plate_yolo11s_full_640.pt")), 1280: YOLO(str(W / "plate_yolo11s_full_1280.pt"))}

    rows = []
    for k in (1, 2, 3, 4):
        n = len(items) // (k * k)
        stats = {m: dict(tp=0, pred=0, gt=0, t=0.0) for m in ("cascade", "directe 640", "directe 1280")}
        for mi in range(n):
            img, gts = mosaic(items[mi * k * k:(mi + 1) * k * k], k)
            for m in stats:
                sync(); t = time.perf_counter()
                if m == "cascade":
                    preds = [p.box for p in cascade.detect(img).plates]
                else:
                    sz = int(m.split()[1])
                    preds = direct[sz].predict(img, conf=0.25, imgsz=sz, verbose=False)[0].boxes.xyxy.tolist()
                sync(); stats[m]["t"] += time.perf_counter() - t
                stats[m]["tp"] += match(preds, gts)
                stats[m]["pred"] += len(preds)
                stats[m]["gt"] += len(gts)
            if k == 4 and mi == 0:  # figure de démonstration
                for m, name in (("cascade", "cascade"), ("directe 640", "directe640")):
                    vis = img.copy()
                    preds = ([p.box for p in cascade.detect(img).plates] if m == "cascade" else
                             direct[640].predict(img, conf=0.25, imgsz=640, verbose=False)[0].boxes.xyxy.tolist())
                    for g in gts:
                        draw_box(vis, g, None, MUTED)
                    for p in preds:
                        draw_box(vis, p, None, ACCENT)
                    cv2.imwrite(str(OUT_FIG / f"mosaique4x4_{name}.jpg"),
                                cv2.resize(vis, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        plate_h = np.median([(g[3] - g[1]) for _, g in items]) * min(TW / 1000, TH / 750)
        for m, s in stats.items():
            rows.append(dict(mosaique=f"{k}x{k}", voitures_par_image=k * k, resolution=f"{k * TW}x{k * TH}",
                             methode=m, rappel_pct=100 * s["tp"] / s["gt"],
                             precision_pct=100 * s["tp"] / max(1, s["pred"]),
                             ms_par_image=1000 * s["t"] / n))
            print(f"{k}x{k} ({k * TW}x{k * TH})  {m:13s} rappel={rows[-1]['rappel_pct']:5.1f}%  "
                  f"précision={rows[-1]['precision_pct']:5.1f}%  {rows[-1]['ms_par_image']:6.0f} ms/image")
    pd.DataFrame(rows).round(2).to_csv(OUT_MET / "plate_cascade_vs_direct_distance.csv", index=False)
