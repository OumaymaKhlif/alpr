"""Visualisation sobre et commune à toutes les étapes du pipeline.

Palette volontairement réduite : neutres + un seul accent discret.
"""
from __future__ import annotations

import cv2
import numpy as np

# Couleurs BGR
INK = (32, 32, 32)          # quasi noir (fond des étiquettes)
PAPER = (245, 245, 245)     # quasi blanc (texte, boîtes secondaires)
ACCENT = (200, 160, 60)     # bleu acier discret (élément principal)
MUTED = (150, 150, 150)     # gris (éléments rejetés / secondaires)


def _thickness(img: np.ndarray) -> int:
    return max(1, round(max(img.shape[:2]) / 500))


def draw_box(img: np.ndarray, box, label: str | None = None, color=ACCENT) -> np.ndarray:
    """Dessine une boîte fine avec une étiquette sombre et lisible."""
    x1, y1, x2, y2 = map(int, box)
    t = _thickness(img)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, t, cv2.LINE_AA)
    if label:
        scale = max(0.45, t * 0.35)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, t // 2))
        pad = max(3, t * 2)
        y_top = max(0, y1 - th - 2 * pad)
        cv2.rectangle(img, (x1, y_top), (x1 + tw + 2 * pad, y_top + th + 2 * pad), INK, -1)
        cv2.rectangle(img, (x1, y_top), (x1 + max(2, t), y_top + th + 2 * pad), color, -1)
        cv2.putText(img, label, (x1 + pad + t, y_top + th + pad), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, PAPER, max(1, t // 2), cv2.LINE_AA)
    return img


def side_by_side(images: list[np.ndarray], titles: list[str], height: int = 360) -> np.ndarray:
    """Planche horizontale d'étapes, même hauteur, titres sobres au-dessus."""
    tiles = []
    for img, title in zip(images, titles):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        w = round(img.shape[1] * height / img.shape[0])
        tile = cv2.resize(img, (w, height), interpolation=cv2.INTER_AREA)
        bar = np.full((32, w, 3), PAPER, np.uint8)
        scale = 0.55  # réduit si le titre dépasse la vignette (photos en portrait)
        while scale > 0.3 and cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > w - 16:
            scale -= 0.05
        cv2.putText(bar, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, scale, INK, 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, tile]))
        tiles.append(np.full((height + 32, 8, 3), PAPER, np.uint8))
    return np.hstack(tiles[:-1])
