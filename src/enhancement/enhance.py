"""Étape 1 : amélioration de la qualité de l'image (réduction de bruit, contraste, luminance).

Contribution du groupe : amélioration ADAPTATIVE.
Un traitement appliqué à l'aveugle abîme les bonnes images (CLAHE amplifie le bruit,
le débruitage lisse les détails, le gamma délave une image déjà claire).
On mesure donc d'abord l'image, puis on n'applique que ce qui est utile, avec la bonne force :

  mesure            ->  décision
  bruit (sigma)     ->  débruitage Non-Local Means, force proportionnelle au bruit
  luminance moyenne ->  correction gamma vers un gris moyen (image trop sombre / trop claire)
  contraste (écart-type de L) -> CLAHE sur la luminance seulement (couleurs préservées)

Ordre : débruitage AVANT gamma/CLAHE, sinon on amplifie le bruit qu'on veut retirer.
Pas de CLAHE sur une image sombre qu'on vient d'éclaircir (voir __call__).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


def estimate_noise(gray: np.ndarray) -> float:
    """Écart-type du bruit, méthode d'Immerkær (1996), « Fast Noise Variance Estimation ».

    Le masque M = [[1,-2,1],[-2,4,-2],[1,-2,1]] annule les structures lisses de l'image
    (différence de deux laplaciens) et ne laisse quasiment que le bruit.
    sigma = sqrt(pi/2) / (6 (W-2)(H-2)) * somme |I * M|
    """
    m = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    resp = cv2.filter2D(gray.astype(np.float32), -1, m)[1:-1, 1:-1]
    if resp.size == 0:  # image trop petite (moins de 3 px de côté) : pas d'estimation possible
        return 0.0
    return float(np.sqrt(np.pi / 2) * np.abs(resp).sum() / (6 * resp.size))


@dataclass
class Diagnosis:
    brightness: float   # moyenne de L (0-255)
    contrast: float     # écart-type de L
    noise: float        # sigma estimé du bruit (niveaux de gris 0-255)

    def __str__(self) -> str:
        return f"luminance {self.brightness:.0f} | contraste {self.contrast:.0f} | bruit {self.noise:.1f}"


@dataclass
class EnhanceResult:
    image: np.ndarray
    diagnosis: Diagnosis
    applied: list[str] = field(default_factory=list)
    stages: list[tuple[str, np.ndarray]] = field(default_factory=list)  # mode debug


class Enhancer:
    def __init__(self, noise_thr: float = 4.0, dark_thr: float = 85, bright_thr: float = 175,
                 contrast_thr: float = 48, target_brightness: float = 115,
                 clahe_clip: float = 2.0, clahe_tiles: int = 8, analysis_side: int = 800):
        self.noise_thr, self.dark_thr, self.bright_thr = noise_thr, dark_thr, bright_thr
        self.contrast_thr, self.target = contrast_thr, target_brightness
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_tiles, clahe_tiles))
        self.analysis_side = analysis_side

    # --- mesure ------------------------------------------------------------
    def diagnose(self, image: np.ndarray) -> Diagnosis:
        s = self.analysis_side / max(image.shape[:2])
        small = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else image
        L = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[..., 0]
        # bruit mesuré à pleine résolution : réduire l'image moyennerait le bruit et le cacherait
        gray = cv2.cvtColor(self._center_crop(image), cv2.COLOR_BGR2GRAY)
        sigma = estimate_noise(gray)
        return Diagnosis(float(L.mean()), float(L.std()), sigma)

    def _center_crop(self, image: np.ndarray) -> np.ndarray:
        """Bruit estimé à pleine résolution sur un morceau central (rapide et non biaisé)."""
        h, w = image.shape[:2]
        c = min(h, w, self.analysis_side)
        return image[(h - c) // 2:(h + c) // 2, (w - c) // 2:(w + c) // 2]

    # --- briques -----------------------------------------------------------
    @staticmethod
    def denoise(image: np.ndarray, sigma: float) -> np.ndarray:
        """Non-Local Means sur la luminance L seulement (3x plus rapide que sur les 3 canaux ;
        le bruit de chrominance est atténué par un léger flou des canaux a/b, peu visibles à l'œil)."""
        h = float(np.clip(0.8 * sigma, 3, 18))
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.fastNlMeansDenoising(lab[..., 0], None, h, 7, 15)
        lab[..., 1:] = cv2.GaussianBlur(lab[..., 1:], (5, 5), 0)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def gamma(self, image: np.ndarray, brightness: float) -> tuple[np.ndarray, float]:
        """Gamma sur L uniquement : (L/255)^g, avec g choisi pour ramener la moyenne vers la cible."""
        m = np.clip(brightness / 255, 0.02, 0.98)
        g = float(np.clip(np.log(self.target / 255) / np.log(m), 0.4, 2.5))
        lut = np.clip(((np.arange(256) / 255) ** g) * 255, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.LUT(lab[..., 0], lut)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), g

    def clahe_l(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[..., 0] = self.clahe.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # --- API ---------------------------------------------------------------
    def __call__(self, image: np.ndarray, mode: str = "adaptive", debug: bool = False) -> EnhanceResult:
        """mode : 'adaptive' (notre méthode), 'fixed' (tout, toujours), 'none'."""
        if mode not in ("adaptive", "fixed", "none"):
            raise ValueError(f"mode inconnu : {mode!r} (attendu : 'adaptive', 'fixed' ou 'none')")
        d = self.diagnose(image)
        res = EnhanceResult(image, d, stages=[("Entrée", image)] if debug else [])
        if mode == "none":
            return res
        out = image
        if mode == "fixed" or d.noise > self.noise_thr:
            out = self.denoise(out, max(d.noise, 5.0))
            res.applied.append(f"débruitage (sigma {d.noise:.1f})")
            if debug:
                res.stages.append(("Débruitage", out))
        if mode == "fixed" or d.brightness < self.dark_thr or d.brightness > self.bright_thr:
            out, g = self.gamma(out, d.brightness)
            res.applied.append(f"gamma {g:.2f}")
            if debug:
                res.stages.append((f"Luminance (gamma {g:.2f})", out))
        # Pas de CLAHE après avoir éclairci une image sombre : mesuré sur le banc « nuit »,
        # débruitage + gamma = 94.4 % de couverture, + CLAHE = 90.8 % (le CLAHE réamplifie
        # le bruit résiduel des zones sombres, que YOLO prend pour de la texture).
        brightened = mode == "adaptive" and d.brightness < self.dark_thr
        if mode == "fixed" or (d.contrast < self.contrast_thr and not brightened):
            out = self.clahe_l(out)
            res.applied.append("CLAHE")
            if debug:
                res.stages.append(("Contraste (CLAHE)", out))
        res.image = out
        return res
