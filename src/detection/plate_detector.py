"""Étape 3 : détection de la plaque DANS chaque voiture (cascade).

image -> VehicleDetector -> pour chaque voiture : découpe -> YOLO plaque
      -> boîte de la plaque ramenée dans les coordonnées de l'image redressée.

Le modèle est entraîné sur des découpes de voitures (scripts/build_plate_dataset.py),
donc il voit à l'entraînement exactement ce qu'il voit à l'inférence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from src.detection.vehicle_detector import LABELS_FR, Vehicle, VehicleDetector, VehicleResult
from src.utils.viz import ACCENT, MUTED, PAPER, draw_box, side_by_side

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "models/weights/plate_yolo11s_crops_640.pt"


@dataclass
class Plate:
    box: tuple[int, int, int, int]   # dans l'image redressée
    confidence: float
    vehicle: Vehicle

    def crop(self, image: np.ndarray, pad: float = 0.0) -> np.ndarray:
        x1, y1, x2, y2 = self.box
        px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
        h, w = image.shape[:2]
        return image[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]


@dataclass
class DetectionResult:
    vehicles: VehicleResult
    plates: list[Plate] = field(default_factory=list)

    @property
    def image(self) -> np.ndarray:
        return self.vehicles.image


class PlateDetector:
    def __init__(self, weights: str | Path = DEFAULT_WEIGHTS, conf: float = 0.25,
                 imgsz: int = 640, vehicle_detector: VehicleDetector | None = None,
                 max_per_vehicle: int = 1, device=None):
        self.model = YOLO(str(weights))
        self.conf, self.imgsz, self.max_per_vehicle = conf, imgsz, max_per_vehicle
        self.vehicles = vehicle_detector or VehicleDetector()
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")

    def detect_in_crop(self, crop: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
        r = self.model.predict(crop, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        out = [(tuple(int(v) for v in b.xyxy[0].tolist()), float(b.conf)) for b in r.boxes]
        return sorted(out, key=lambda t: -t[1])[:self.max_per_vehicle]

    def detect(self, image: np.ndarray) -> DetectionResult:
        """Image BGR -> voitures + plaques (coordonnées dans l'image redressée)."""
        vres = self.vehicles.detect(image)
        plates = []
        for v in vres.vehicles:
            vx1, vy1 = v.box[:2]
            for (x1, y1, x2, y2), c in self.detect_in_crop(v.crop(vres.image)):
                plates.append(Plate((x1 + vx1, y1 + vy1, x2 + vx1, y2 + vy1), c, v))
        return DetectionResult(vres, self._dedupe(plates))

    @staticmethod
    def _dedupe(plates: list[Plate], iou_thr: float = 0.5) -> list[Plate]:
        """Une même plaque peut être vue depuis deux voitures qui se chevauchent."""
        def iou(a, b):
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy
            return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)
        kept = []
        for p in sorted(plates, key=lambda p: -p.confidence):
            if all(iou(p.box, k.box) < iou_thr for k in kept):
                kept.append(p)
        return kept

    # --- visualisation des étapes (mode debug) ----------------------------
    @staticmethod
    def draw(res: DetectionResult) -> np.ndarray:
        vis = res.image.copy()
        plate_vehicles = {id(p.vehicle) for p in res.plates}
        for v in res.vehicles.vehicles:
            color = ACCENT if id(v) in plate_vehicles else MUTED
            draw_box(vis, v.box, f"{LABELS_FR[v.cls]} {v.confidence:.2f}", color)
        for p in res.plates:
            draw_box(vis, p.box, f"plaque {p.confidence:.2f}", PAPER)
        return vis

    def stages(self, image: np.ndarray) -> np.ndarray:
        """Planche : entrée -> voitures -> voiture retenue + plaque -> plaque découpée."""
        res = self.detect(image)
        v_vis = VehicleDetector.draw(res.vehicles)
        if not res.plates:
            return side_by_side([image, v_vis], ["Entrée", "Voitures (aucune plaque)"])
        p = res.plates[0]
        car = p.vehicle.crop(res.image).copy()
        vx1, vy1 = p.vehicle.box[:2]
        draw_box(car, (p.box[0] - vx1, p.box[1] - vy1, p.box[2] - vx1, p.box[3] - vy1),
                 f"plaque {p.confidence:.2f}", ACCENT)
        return side_by_side([image, v_vis, car, p.crop(res.image, pad=0.08)],
                            ["1. Entrée", "2. Voitures détectées", "3. Plaque dans la voiture", "4. Plaque extraite"])
