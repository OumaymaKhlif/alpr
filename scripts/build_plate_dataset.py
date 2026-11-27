"""Construit le dataset YOLO pour l'étape 3 (détection de plaque DANS une voiture).

Pour coller exactement à l'inférence en cascade, on n'entraîne pas sur l'image
entière mais sur la découpe de la voiture produite par l'étape 2 :
  image -> VehicleDetector (orientation auto + marge) -> voiture contenant la plaque
        -> découpe + boîte de plaque recalculée dans la découpe -> format YOLO.

On génère aussi la variante « image entière » (redressée) pour l'ablation
cascade vs. détection directe.

Découpage : test officiel (142) conservé intact ; train officiel (567) -> 85 % train / 15 % val.

Usage : python scripts/build_plate_dataset.py
"""
from __future__ import annotations

import random
import shutil
import sys
from pathlib import Path

import torch
import cv2
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detection.vehicle_detector import VehicleDetector, rotate_box  # noqa: E402

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"
OUT = ROOT / "data/processed"
SEED, VAL_FRAC = 0, 0.15


def inside_ratio(inner, outer) -> float:
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1) / max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def yolo_line(box, w, h) -> str:
    x1, y1, x2, y2 = box
    return f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"


def write(root: Path, split: str, name: str, img, box) -> None:
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "images" / split / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    h, w = img.shape[:2]
    (root / "labels" / split / Path(name).with_suffix(".txt")).write_text(yolo_line(box, w, h))


def yaml(root: Path) -> None:
    (root / "data.yaml").write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: plate\n")


if __name__ == "__main__":
    gt = pd.read_csv(ROOT / "results/metrics/tn_dataset_boxes.csv")
    rng = random.Random(SEED)
    train_files = sorted(gt[gt.split == "train"].file)
    val_set = set(rng.sample(train_files, round(len(train_files) * VAL_FRAC)))

    crops_root, full_root = OUT / "plates_in_vehicle", OUT / "plates_full"
    for r in (crops_root, full_root):
        shutil.rmtree(r, ignore_errors=True)

    det = VehicleDetector("yolo11s.pt")
    rows = []
    for r in tqdm(list(gt.itertuples()), desc="découpes"):
        split = "test" if r.split == "test" else ("val" if r.file in val_set else "train")
        name = f"{r.split}_{r.file}"
        img = cv2.imread(str(DATA / r.split / r.file))
        h, w = img.shape[:2]
        res = det.detect(img)
        plate = rotate_box((r.x1, r.y1, r.x2, r.y2), res.rotation, w, h)

        write(full_root, split, name, res.image, plate)  # variante image entière (redressée)

        veh = max(res.vehicles, key=lambda v: inside_ratio(plate, v.box), default=None)
        if veh is None or inside_ratio(plate, veh.box) < 0.9:
            rows.append(dict(name=name, split=split, ok=False))
            continue
        vx1, vy1, vx2, vy2 = veh.box
        crop = res.image[vy1:vy2, vx1:vx2]
        px1, py1 = max(0, plate[0] - vx1), max(0, plate[1] - vy1)
        px2, py2 = min(vx2 - vx1, plate[2] - vx1), min(vy2 - vy1, plate[3] - vy1)
        write(crops_root, split, name, crop, (px1, py1, px2, py2))
        rows.append(dict(name=name, split=split, ok=True, rotation=res.rotation,
                         crop_w=crop.shape[1], crop_h=crop.shape[0], vehicle_box=veh.box))

    for r in (crops_root, full_root):
        yaml(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "plates_in_vehicle_index.csv", index=False)
    print(df.groupby("split").ok.agg(["sum", "count"]).rename(columns={"sum": "découpes", "count": "images"}))
    print("taille des découpes (médiane) :", int(df.crop_w.median()), "x", int(df.crop_h.median()))
