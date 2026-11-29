"""Pipeline complet : image -> véhicules -> plaques -> texte du matricule."""
from __future__ import annotations

from dataclasses import dataclass  # structure de résultat

import numpy as np  # type des images

from src.enhancement.quality import check_plate_quality  # contrôle de qualité de la plaque
from src.plate_preprocessing.rectify import rectify  # redressement de la plaque
CONF_MIN = 0.5 # seuil de confiance : en dessous, la lecture est « à vérifier » (calibré avec eval_pipeline.py)


@dataclass
class PlateResult:
    box: tuple            # boîte de la plaque (x1, y1, x2, y2) dans l'image analysée
    plate_confidence: float   # confiance du détecteur de plaques
    vehicle_cls: str    # classe du véhicule (code YOLO)
    vehicle_confidence: float  # confiance du détecteur de véhicules
    text: str             # groupes de chiffres lus, séparés par un espace
    confidence: float     # confiance de l'OCR
    valid: bool           # format tunisien valide ?
    reliable: bool        # format valide ET confiance >= CONF_MIN
    attempt: int          # essai de lecture retenu (1 = modèle fine-tuné)
    quality: str          # mesures de qualité de la plaque
    enhanced: bool        # la plaque a-t-elle été améliorée avant la lecture ?
    debug: dict | None = None  # images intermédiaires (mode debug)


class ALPR:
    def __init__(self, detector=None, enhancer=None, reader=None):
        if detector is None:  # chargement par défaut (les tests peuvent injecter des faux modules)
            from src.detection.plate_detector import PlateDetector
            from src.detection.vehicle_detector import VehicleDetector
            detector = PlateDetector(vehicle_detector=VehicleDetector("yolo11s.pt"))
        if enhancer is None:
            from src.enhancement.enhance import Enhancer
            enhancer = Enhancer()
        if reader is None:
            from src.ocr.best import read_best
            reader = read_best
        self.detector, self.enhancer, self.reader = detector, enhancer, reader

    def run(self, image: np.ndarray, debug: bool = False) -> list[PlateResult]:
        res = self.detector.detect(image)  # 1. détection d'abord, sur l'image brute
        if not res.plates:  # aucune plaque : image probablement difficile
            res = self.detector.detect(self.enhancer(image, mode="adaptive").image)  # on améliore l'image entière et on relance
        self.last_image = res.image  # image dans laquelle les boîtes sont exprimées (après rotation éventuelle)
        out = []
        for p in res.plates:  # chaque plaque trouvée
            crop = p.crop(res.image, pad=0.15)  # plaque découpée
            if crop.size == 0 or min(crop.shape[:2]) < 8:  # plaque vide ou minuscule (illisible) : on l'ignore
                continue
            q = check_plate_quality(crop)  # 2. contrôle de qualité
            if not q.ok:  # mauvaise qualité : on améliore le crop seulement
                crop = self.enhancer(crop, mode="adaptive").image
            rr = rectify(crop)  # 3. redressement
            r = self.reader(rr.warped)  # 4. lecture OCR avec secours et validation
            out.append(PlateResult(
                box=tuple(p.box), plate_confidence=float(p.confidence),
                vehicle_cls=str(p.vehicle.cls), vehicle_confidence=float(p.vehicle.confidence),
                text=r.text, confidence=float(r.confidence), valid=bool(r.is_valid_format),
                attempt=int(r.extras.get("attempt", 0)), quality=str(q), enhanced=not q.ok,
                reliable=bool(r.is_valid_format) and r.confidence >= CONF_MIN,
                debug=dict(crop=crop, rectified=rr.warped) if debug else None))
        return out