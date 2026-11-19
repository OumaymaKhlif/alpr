"""Entraîne le détecteur de plaques (étape 3).

  --data crops : découpes de voitures (cascade, version principale)
  --data full  : images entières (ablation : détection directe sans voiture)

Usage :
  python scripts/train_plate_detector.py --data crops
  python scripts/train_plate_detector.py --data full
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"crops": "plates_in_vehicle", "full": "plates_full"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=DATASETS, default="crops")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    name = f"{Path(args.model).stem}_{args.data}_{args.imgsz}"
    model = YOLO(str(ROOT / "models/weights" / args.model))
    model.train(
        data=str(ROOT / "data/processed" / DATASETS[args.data] / "data.yaml"),
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, patience=25,
        seed=0, deterministic=True, workers=4, cos_lr=True, close_mosaic=10,
        project=str(ROOT / "runs/plates"), name=name, exist_ok=True, plots=True,
    )
    best = ROOT / "runs/plates" / name / "weights/best.pt"
    dst = ROOT / "models/weights" / f"plate_{name}.pt"
    shutil.copy(best, dst)
    print(f"Meilleurs poids copiés dans {dst}")
