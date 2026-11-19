"""Étape 2 : détection des véhicules (YOLO11 pré-entraîné sur COCO).

Les classes COCO utiles existent déjà : car, motorcycle, bus, truck.
Le but de l'étape est de réduire la zone de recherche de la plaque.

Améliorations du groupe (mesurées dans scripts/eval_vehicle_detection.py) :
  1. Orientation automatique : certaines photos sont enregistrées tournées de 90°
     sans EXIF. Si AUCUN véhicule n'est trouvé, on réessaie à 90° et 270° et on
     garde la rotation seulement si elle donne un véhicule très confiant (>= 0.5).
     Règle calibrée sur le dataset : les vraies images tournées donnent 0 détection
     à 0° puis >= 0.71 après rotation ; les gros plans droits donnent déjà une
     détection faible à 0° et ne doivent pas être tournés. 180° n'est pas testé
     (cas quasi inexistant, et source de fausses rotations).
  2. Marge : la boîte est agrandie (surtout vers le bas) car la plaque est souvent
     sur le pare-chocs, juste à la limite de la boîte prédite.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.utils.viz import draw_box

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models/weights"

# id COCO -> nom
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
LABELS_FR = {"car": "voiture", "motorcycle": "moto", "bus": "bus", "truck": "camion"}

# rotation (degrés, sens horaire) -> code OpenCV
_ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rotate_image(image: np.ndarray, angle: int) -> np.ndarray:
    return image if angle == 0 else cv2.rotate(image, _ROT[angle])


def rotate_box(box, angle: int, w: int, h: int) -> tuple[int, int, int, int]:
    """Transforme une boîte de l'image d'origine (w x h) vers l'image tournée de `angle`."""
    x1, y1, x2, y2 = box
    if angle == 0:
        return box
    if angle == 90:
        pts = [(h - y, x) for x, y in ((x1, y1), (x2, y2))]
    elif angle == 180:
        pts = [(w - x, h - y) for x, y in ((x1, y1), (x2, y2))]
    else:  # 270
        pts = [(y, w - x) for x, y in ((x1, y1), (x2, y2))]
    xs, ys = zip(*pts)
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


@dataclass
class Vehicle:
    box: tuple[int, int, int, int]   # x1, y1, x2, y2 (dans l'image redressée)
    cls: str                          # car / motorcycle / bus / truck
    confidence: float

    def crop(self, image: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = self.box
        return image[y1:y2, x1:x2]


@dataclass
class VehicleResult:
    image: np.ndarray          # image redressée (à utiliser pour toutes les étapes suivantes)
    rotation: int              # rotation appliquée (0, 90, 180, 270)
    vehicles: list[Vehicle]


class VehicleDetector:
    def __init__(self, model: str = "yolo11s.pt", conf: float = 0.25, iou: float = 0.5,
                 imgsz: int = 640, device: str | int | None = None,
                 auto_orient: bool = True, orient_conf: float = 0.5,
                 margin: tuple[float, float, float, float] = (0.03, 0.03, 0.03, 0.10)):
        """
        auto_orient : si aucun véhicule n'est détecté, essaie 90° et 270° ;
                      la rotation n'est gardée que si un véhicule >= orient_conf apparaît.
        margin      : agrandissement (gauche, haut, droite, bas) en fraction de la boîte.
        """
        path = WEIGHTS / model
        self.model = YOLO(str(path) if path.exists() else model)
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.auto_orient, self.orient_conf, self.margin = auto_orient, orient_conf, margin
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")

    # --- détection brute -------------------------------------------------
    def _predict(self, image: np.ndarray) -> list[Vehicle]:
        r = self.model.predict(image, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                               classes=list(VEHICLE_CLASSES), device=self.device, verbose=False)[0]
        h, w = image.shape[:2]
        ml, mt, mr, mb = self.margin
        out = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            bw, bh = x2 - x1, y2 - y1
            box = (int(max(0, x1 - ml * bw)), int(max(0, y1 - mt * bh)),
                   int(min(w, x2 + mr * bw)), int(min(h, y2 + mb * bh)))
            out.append(Vehicle(box, VEHICLE_CLASSES[int(b.cls)], float(b.conf)))
        return sorted(out, key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1]), reverse=True)

    # --- API principale ----------------------------------------------------
    def detect(self, image: np.ndarray) -> VehicleResult:
        """Image BGR -> image redressée + véhicules."""
        vehicles = self._predict(image)
        best = VehicleResult(image, 0, vehicles)
        if self.auto_orient and not vehicles:
            best_conf = self.orient_conf
            for angle in (90, 270):
                rotated = rotate_image(image, angle)
                cand = self._predict(rotated)
                c = max((v.confidence for v in cand), default=0.0)
                if c >= best_conf:
                    best, best_conf = VehicleResult(rotated, angle, cand), c
        return best

    def __call__(self, image: np.ndarray) -> list[Vehicle]:
        return self.detect(image).vehicles

    @staticmethod
    def draw(result: VehicleResult) -> np.ndarray:
        """Visualisation de l'étape (mode debug)."""
        vis = result.image.copy()
        for v in result.vehicles:
            draw_box(vis, v.box, f"{LABELS_FR[v.cls]} {v.confidence:.2f}")
        return vis
