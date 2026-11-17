"""Contrat commun entre les deux membres du binôme.

Personne A (détection) implémente `detect_plates`.
Personne B (lecture)   implémente `read_plate`.
Tant que ces signatures ne changent pas, chacun avance sans attendre l'autre.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PlateDetection:
    """Une plaque détectée dans l'image d'origine."""
    crop: np.ndarray                      # image BGR de la plaque découpée
    box: tuple[int, int, int, int]        # (x1, y1, x2, y2) dans l'image d'origine
    confidence: float                     # score du détecteur de plaques
    vehicle_box: tuple[int, int, int, int] | None = None
    vehicle_class: str | None = None      # "car", "truck", "bus", "motorcycle"


@dataclass
class PlateReading:
    """Résultat de la lecture d'une plaque."""
    text: str                             # ex. "123 تونس 4567" ou "123456 ن ت"
    confidence: float
    is_valid_format: bool = False         # respecte le format tunisien ?
    raw_text: str = ""                    # sortie brute de l'OCR avant correction
    extras: dict = field(default_factory=dict)


def detect_plates(image: np.ndarray) -> list[PlateDetection]:
    """[Personne A] Image BGR -> liste des plaques détectées."""
    raise NotImplementedError


def read_plate(plate_crop: np.ndarray) -> PlateReading:
    """[Personne B] Image BGR d'une plaque -> texte lu et validé."""
    raise NotImplementedError
