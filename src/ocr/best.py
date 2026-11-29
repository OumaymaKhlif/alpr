"""Phase 7 : lecture avec secours. On garde la première lecture au format valide."""
from __future__ import annotations

import numpy as np  # type des images

from src.enhancement.sharpen import sharpen_plate  # netteté (phase 5), utilisée comme lecture de secours
from src.interfaces import PlateReading  # structure de résultat commune
from src.ocr.reader import read_plate, read_plate_custom  # OCR fine-tuné et OCR d'origine
from src.ocr.validate import validate  # contrôle du format tunisien


def read_best(plate: np.ndarray) -> PlateReading:
    """Plaque redressée -> première lecture valide parmi 3 essais, sinon la plus confiante (marquée invalide)."""
    attempts = (
        lambda: read_plate_custom(plate),                        # 1. modèle fine-tuné
        lambda: read_plate_custom(sharpen_plate(plate, True)),   # 2. fine-tuné sur plaque avec netteté
        lambda: read_plate(plate),                               # 3. EasyOCR d'origine
    )
    best = None  # meilleure lecture invalide, au cas où aucune ne soit valide
    for k, run in enumerate(attempts, 1):  # les essais sont lancés un par un (les suivants seulement si besoin)
        r = validate(run())  # lecture + contrôle du format
        r.extras["attempt"] = k  # numéro de l'essai retenu
        if r.is_valid_format:  # format correct : on s'arrête
            return r
        if best is None or r.confidence > best.confidence:  # sinon on garde la plus confiante
            best = r
    return best