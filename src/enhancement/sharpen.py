"""Phase 5 : netteté douce de la plaque redressée (unsharp mask), seulement si elle est floue."""
from __future__ import annotations

import cv2  # traitement d'image
import numpy as np  # tableaux d'images


def sharpen_plate(plate: np.ndarray, blurry: bool, amount: float = 1.0, sigma: float = 1.5) -> np.ndarray:
    if not blurry:  # plaque déjà nette : on n'y touche pas
        return plate
    blur = cv2.GaussianBlur(plate, (0, 0), sigma)  # version floutée de la plaque
    return cv2.addWeighted(plate, 1 + amount, blur, -amount, 0)  # plaque*(1+a) - flou*a : renforce les contours