"""Évaluation de l'étape 1 (amélioration d'image).

Le dataset est presque entièrement composé de photos de jour, propres : on ne peut pas
y montrer un gain. On construit donc un BANC DÉGRADÉ reproductible à partir des
142 images de test, avec des dégradations réalistes :
  nuit        : image assombrie (gamma 2.2, x0.35) + bruit capteur (sigma 12)
  bruit       : bruit gaussien sigma 25
  contraste   : contraste divisé par 3 (brouillard, vitre sale)
  surexposé   : image délavée (gamma 0.35)
  propre      : image d'origine (vérifie qu'on n'abîme pas les bonnes images)

Méthodes comparées : aucune, fixe (tout toujours), adaptative (notre contribution).
Mesures : couverture des plaques par une voiture détectée (étape 2), confiance moyenne,
PSNR / SSIM par rapport à l'image propre, temps de traitement.

Usage : python scripts/eval_enhancement.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detection.vehicle_detector import VehicleDetector, rotate_box  # noqa: E402
from src.enhancement.enhance import Enhancer  # noqa: E402
from src.utils.viz import side_by_side  # noqa: E402

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"
OUT_MET, OUT_FIG = ROOT / "results/metrics", ROOT / "results/figures/enhancement"
MAX_SIDE = 1280


def degrade(img: np.ndarray, kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = img.astype(np.float32) / 255
    if kind == "nuit":
        x = (x ** 2.2) * 0.35 + rng.normal(0, 12 / 255, x.shape)
    elif kind == "bruit":
        x = x + rng.normal(0, 25 / 255, x.shape)
    elif kind == "contraste":
        x = 0.5 + (x - 0.5) / 3
    elif kind == "surexposé":
        x = x ** 0.35
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


FIGURES_ONLY = "--figures-only" in sys.argv  # régénère les planches sans refaire les mesures
ASCII = {"surexposé": "surexpose"}


def save_panel(clean: np.ndarray, er, kind: str, i: int) -> None:
    """Planche : référence propre -> entrée dégradée -> chaque traitement appliqué."""
    imgs, titles = zip(*[(st, name) for name, st in er.stages])
    titles = (f"Entrée ({kind})" if kind != "propre" else "Entrée", *titles[1:])
    cv2.imwrite(str(OUT_FIG / f"etapes_{ASCII.get(kind, kind)}_{i}.jpg"),
                side_by_side([clean, *imgs], ["Référence propre", *titles], height=300))


def inside_ratio(inner, outer) -> float:
    ix = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return ix * iy / max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))


if __name__ == "__main__":
    gt = pd.read_csv(ROOT / "results/metrics/tn_dataset_boxes.csv")
    gt = gt[gt.split == "test"]
    det, enh = VehicleDetector("yolo11s.pt"), Enhancer()
    kinds = ["propre", "nuit", "bruit", "contraste", "surexposé"]
    methods = {"aucune": "none", "fixe": "fixed", "adaptative": "adaptive"}  # nom affiché -> mode
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    for f in OUT_FIG.glob("*.jpg"):
        f.unlink()

    def load(r):
        clean = cv2.imread(str(DATA / r.split / r.file))
        s = min(1.0, MAX_SIDE / max(clean.shape[:2]))
        clean = cv2.resize(clean, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else clean
        return clean, tuple(int(v * s) for v in (r.x1, r.y1, r.x2, r.y2))

    if FIGURES_ONLY:
        for i, r in enumerate(gt.head(3).itertuples()):
            clean, _ = load(r)
            for kind in kinds:
                img = clean if kind == "propre" else degrade(clean, kind, seed=i)
                save_panel(clean, enh(img, mode="adaptive", debug=True), kind, i)
        print(f"Figures : {OUT_FIG}")
        sys.exit(0)

    rows = []
    for i, r in enumerate(gt.itertuples()):
        clean, plate = load(r)
        for kind in kinds:
            img = clean if kind == "propre" else degrade(clean, kind, seed=i)
            for m, mode in methods.items():
                t = time.perf_counter()
                er = enh(img, mode=mode, debug=(i < 3 and mode == "adaptive"))
                dt = time.perf_counter() - t
                res = det.detect(er.image)
                h, w = img.shape[:2]
                p = rotate_box(plate, res.rotation, w, h)
                best = max(res.vehicles, key=lambda v: inside_ratio(p, v.box), default=None)
                cov = best is not None and inside_ratio(p, best.box) >= 0.9
                rows.append(dict(file=r.file, degradation=kind, methode=m, couvert=cov,
                                 conf=best.confidence if cov else 0.0,
                                 psnr=min(60.0, peak_signal_noise_ratio(clean, er.image)),  # identique -> 60 dB
                                 ssim=structural_similarity(clean, er.image, channel_axis=2),
                                 ms=1000 * dt, traitements=" + ".join(er.applied) or "aucun"))
                if er.stages:
                    save_panel(clean, er, kind, i)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_MET / "enhancement_details.csv", index=False)
    table = df.groupby(["degradation", "methode"], sort=False).agg(
        couverture_pct=("couvert", lambda x: 100 * x.mean()), conf=("conf", "mean"),
        psnr=("psnr", "mean"), ssim=("ssim", "mean"), ms=("ms", "mean")).round(3)
    table.to_csv(OUT_MET / "enhancement_comparison.csv")
    print(table.to_string())
    print("\nTraitements choisis par la méthode adaptative :")
    a = df[df.methode == "adaptative"]
    print(a.groupby("degradation", sort=False).traitements.agg(lambda x: x.value_counts().head(3).to_dict()).to_string())
