"""Contrôle de qualité d'un crop de plaque : décide s'il faut l'améliorer avant l'OCR."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PlateQuality:
    sharpness: float    # netteté (variance du Laplacien, crop normalisé)
    brightness: float   # luminance moyenne (0-255)
    contrast: float     # écart-type de la luminance
    height: int         # hauteur du crop en pixels
    ok: bool            # True = lisible tel quel, pas d'amélioration
    reasons: list[str]  # pourquoi le crop est jugé mauvais

    def __str__(self) -> str:
        return (f"netteté {self.sharpness:.0f} | luminance {self.brightness:.0f} | "
                f"contraste {self.contrast:.0f} | hauteur {self.height}px")


def check_plate_quality(crop: np.ndarray, min_sharp: float = 200.0, dark: float = 60.0,
                        bright: float = 200.0, min_contrast: float = 25.0) -> PlateQuality:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)           # niveaux de gris
    h = gray.shape[0]                                        # hauteur d'origine
    s = 64 / h                                               # on normalise à 64 px de haut
    norm = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)  # netteté comparable entre tailles
    sharp = float(cv2.Laplacian(norm, cv2.CV_64F).var())     # variance du Laplacien : élevée = net
    mean, std = float(gray.mean()), float(gray.std())        # luminance et contraste
    reasons = []                                             # liste des défauts détectés
    if sharp < min_sharp:
        reasons.append("flou")
    if mean < dark:
        reasons.append("sombre")
    if mean > bright:
        reasons.append("surexposé")
    if std < min_contrast:
        reasons.append("contraste faible")
    return PlateQuality(sharp, mean, std, h, not reasons, reasons)