"""Évaluation de l'étape 2 (détection des véhicules) sur le dataset tunisien.

Le dataset n'a pas de boîtes de véhicules, mais il a la boîte de la plaque.
Métrique indirecte, exactement celle qui compte pour la suite du pipeline :
  - couverture : % de plaques entièrement contenues (>= 90 %) dans une voiture détectée.
    Une plaque hors de toute voiture détectée est perdue pour l'étape 3.
  - réduction de la zone de recherche : surface voiture / surface image.
  - FPS.

Deux expériences :
  A. comparaison des modèles YOLO11 n / s / m (avec les améliorations) ;
  B. ablation des améliorations du groupe (orientation auto, marge) sur le modèle retenu.

Usage : python scripts/eval_vehicle_detection.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import torch
import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detection.vehicle_detector import VehicleDetector, rotate_box  # noqa: E402
from src.utils.viz import MUTED, draw_box, side_by_side  # noqa: E402

BOXES_CSV = ROOT / "results/metrics/tn_dataset_boxes.csv"
DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"
OUT_MET, OUT_FIG = ROOT / "results/metrics", ROOT / "results/figures/vehicle_detection"
NO_MARGIN = (0.0, 0.0, 0.0, 0.0)


def inside_ratio(inner, outer) -> float:
    """Fraction de `inner` contenue dans `outer`."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    return inter / max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def evaluate(det: VehicleDetector, gt: pd.DataFrame, name: str) -> tuple[dict, pd.DataFrame]:
    det.detect(np.zeros((640, 640, 3), np.uint8))  # échauffement GPU
    rows, t_total = [], 0.0
    for r in gt.itertuples():
        img = cv2.imread(str(DATA / r.split / r.file))
        sync(); t = time.perf_counter()
        res = det.detect(img)
        sync(); t_total += time.perf_counter() - t
        h, w = img.shape[:2]
        plate = rotate_box((r.x1, r.y1, r.x2, r.y2), res.rotation, w, h)
        best = max(res.vehicles, key=lambda v: inside_ratio(plate, v.box), default=None)
        ratio = inside_ratio(plate, best.box) if best else 0.0
        area = ((best.box[2] - best.box[0]) * (best.box[3] - best.box[1]) / (h * w)
                if best and ratio >= 0.9 else np.nan)
        rows.append(dict(split=r.split, file=r.file, rotation=res.rotation, n_vehicles=len(res.vehicles),
                         plate_inside=ratio, covered=ratio >= 0.9, search_area=area,
                         cls=best.cls if best else None, conf=best.confidence if best else np.nan))
    df = pd.DataFrame(rows)
    summary = dict(config=name,
                   couverture_pct=100 * df.covered.mean(),
                   plaques_perdues=int((~df.covered).sum()),
                   images_tournees=int((df.rotation != 0).sum()),
                   vehicules_par_image=df.n_vehicles.mean(),
                   zone_recherche_pct=100 * df.search_area.mean(),
                   fps=len(df) / t_total)
    print(f"  {name:38s} couverture={summary['couverture_pct']:5.1f}%  perdues={summary['plaques_perdues']:2d}  "
          f"tournées={summary['images_tournees']:2d}  fps={summary['fps']:.1f}")
    return summary, df


def figures(det: VehicleDetector, df: pd.DataFrame, gt: pd.DataFrame) -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    for f in OUT_FIG.glob("*.jpg"):
        f.unlink()
    merged = df.merge(gt, on=["split", "file"])

    def render(r):
        img = cv2.imread(str(DATA / r.split / r.file))
        res = det.detect(img)
        vis = det.draw(res)
        h, w = img.shape[:2]
        draw_box(vis, rotate_box((r.x1, r.y1, r.x2, r.y2), res.rotation, w, h), None, MUTED)
        return img, vis, res.rotation

    for i, r in enumerate(merged[merged.covered & (merged.rotation == 0)].sample(6, random_state=1).itertuples()):
        img, vis, _ = render(r)
        cv2.imwrite(str(OUT_FIG / f"etape2_exemple_{i}.jpg"),
                    side_by_side([img, vis], ["Entrée", "Étape 2 : véhicules détectés"]))
    for i, r in enumerate(merged[merged.rotation != 0].head(4).itertuples()):
        img, vis, rot = render(r)
        cv2.imwrite(str(OUT_FIG / f"orientation_{i}.jpg"),
                    side_by_side([img, vis], ["Entrée (enregistrée tournée)", f"Redressée de {rot}° + détection"]))
    for i, r in enumerate(merged[~merged.covered].itertuples()):
        _, vis, _ = render(r)
        cv2.imwrite(str(OUT_FIG / f"echec_{i}_{r.split}_{r.file}"), vis)
    print(f"Figures : {OUT_FIG}")


if __name__ == "__main__":
    gt = pd.read_csv(BOXES_CSV)

    print("A. Comparaison des modèles (orientation auto + marge)")
    models = {}
    for m in ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt"):
        models[m] = evaluate(VehicleDetector(m), gt, m)
    pd.DataFrame([s for s, _ in models.values()]).round(2).to_csv(OUT_MET / "vehicle_models.csv", index=False)

    chosen = "yolo11s.pt"
    print(f"\nB. Ablation sur {chosen}")
    configs = {
        "baseline (YOLO seul)": dict(auto_orient=False, margin=NO_MARGIN),
        "+ marge": dict(auto_orient=False),
        "+ orientation auto": dict(margin=NO_MARGIN),
        "+ orientation auto + marge (final)": dict(),
    }
    ablation = [evaluate(VehicleDetector(chosen, **kw), gt, name)[0] for name, kw in configs.items()]
    pd.DataFrame(ablation).round(2).to_csv(OUT_MET / "vehicle_ablation.csv", index=False)
    print("\n" + pd.DataFrame(ablation).round(2).to_string(index=False))

    final_df = models[chosen][1]
    final_df.to_csv(OUT_MET / "vehicle_eval_final.csv", index=False)
    figures(VehicleDetector(chosen), final_df, gt)
