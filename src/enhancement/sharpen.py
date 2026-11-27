"""Phase 5 : netteté de la plaque. nette = image + force * (image - image_floutée)"""
from __future__ import annotations

from dataclasses import dataclass  # pour définir la structure du résultat
import torch
import cv2  # traitement d'image
import numpy as np  # tableaux d'images

from src.enhancement.quality import check_plate_quality  # contrôle qualité de ta binôme


@dataclass
class SharpenResult:
    image: np.ndarray   # plaque après traitement (inchangée si déjà nette)
    applied: bool       # True si la netteté a été appliquée
    before: float       # netteté avant (variance du Laplacien)
    after: float        # netteté après


def sharpness(img: np.ndarray) -> float:
    return check_plate_quality(img).sharpness  # même mesure que quality.py, donc comparable


def unsharp(img: np.ndarray, amount: float = 1.5, sigma: float = 1.5) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), sigma)  # version floutée de la plaque
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)  # img*(1+a) - blur*a : renforce les contours


def sharpen_plate(img: np.ndarray, force: bool = False, amount: float = 1.5,
                  sigma: float = 1.5) -> SharpenResult:
    q = check_plate_quality(img)  # mesure netteté, luminance, contraste
    if not force and "flou" not in q.reasons:  # plaque déjà nette : on n'y touche pas
        return SharpenResult(img, False, q.sharpness, q.sharpness)
    out = unsharp(img, amount, sigma)  # renforcement des contours
    return SharpenResult(out, True, q.sharpness, sharpness(out))  # on remesure après traitement