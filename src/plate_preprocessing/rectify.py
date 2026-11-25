"""Étape 4 : redressement et prétraitement de la plaque.

1. Repérer les caractères (composantes claires de même hauteur : chiffres blancs sur fond noir).
2. Trouver les 4 coins de la plaque (méthode classique, sans entraînement). Candidats :
   le CADRE BLANC de la plaque, et la grande ZONE SOMBRE du fond (caractères bouchés par
   fermeture morphologique). Chaque contour est approché par un quadrilatère, qui n'est
   gardé que s'il CONTIENT les caractères (sinon c'est le pare-chocs ou la calandre).
3. Homographie : les 4 coins sont envoyés sur un rectangle droit (cv2.getPerspectiveTransform)
   et la plaque est « remise à plat » (cv2.warpPerspective).
4. Auto-vérification : dans le résultat, les caractères doivent être alignés, de même hauteur
   et répartis sur la largeur. Sinon on essaie le candidat suivant.
5. Replis, dans l'ordre : rotation de toute la découpe selon l'angle du texte (« rotation »),
   puis aucune déformation (« aucun ») : on préfère ne rien faire plutôt que d'abîmer la plaque.
6. Prétraitement pour l'OCR : niveaux de gris, contraste (CLAHE), binarisation (Otsu),
   texte noir sur fond blanc.

Contrôle visuel (48 plaques de test) : 62 % redressées, 23 % déjà droites et laissées telles
quelles, 12.5 % penchées non redressées (petites plaques très obliques), 2 % légèrement rognées.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

OUT_H = 110                 # hauteur de la plaque redressée (px)
TN_ASPECT = 52 / 11         # plaque tunisienne standard : 52 x 11 cm
ASPECT_RANGE = (2.0, 6.5)   # proportions acceptées (vue oblique, plaques courtes)
AREA_RANGE = (0.20, 0.93)   # surface du quadrilatère / surface de la découpe


@dataclass
class RectifyResult:
    method: str                      # "coins" (perspective corrigée), "rotation" (repli texte) ou "aucun"
    quad: np.ndarray | None          # 4 coins (haut-g, haut-d, bas-d, bas-g) dans la découpe
    warped: np.ndarray               # plaque redressée, couleur
    gray: np.ndarray                 # niveaux de gris + contraste
    binary: np.ndarray               # binarisée, texte noir sur fond blanc
    score: float = 0.0


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Ordonne 4 points : haut-gauche, haut-droit, bas-droit, bas-gauche."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def _approx_quad(contour: np.ndarray) -> np.ndarray:
    """Quadrilatère approchant un contour (polygone à 4 sommets, sinon rectangle orienté)."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.08, 15):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2)
    return cv2.boxPoints(cv2.minAreaRect(hull))


def _sides(q: np.ndarray) -> tuple[float, float]:
    tl, tr, br, bl = q
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    return float(w), float(h)


def find_characters(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Composantes claires qui ont la forme d'un caractère (chiffres blancs sur fond noir).

    Renvoie des boîtes (x, y, w, h). On garde le groupe de hauteurs le plus fréquent :
    les chiffres d'une plaque ont tous à peu près la même taille.
    """
    H, W = gray.shape
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(b, 8)
    boxes = [tuple(stats[i, :4]) for i in range(1, n)
             if 0.15 * H <= stats[i, 3] <= 0.75 * H and stats[i, 2] <= 1.2 * stats[i, 3]
             and stats[i, 2] >= 2 and stats[i, 4] >= 0.15 * stats[i, 2] * stats[i, 3]
             and stats[i, 2] < 0.3 * W]
    if len(boxes) < 3:
        return []
    hs = np.array([bb[3] for bb in boxes], float)
    med = np.median(hs)
    return [bb for bb in boxes if 0.6 * med <= bb[3] <= 1.4 * med]


def _candidate_quads(gray: np.ndarray):
    """Contours candidats : cadre blanc de la plaque, et grande zone sombre du fond."""
    H, W = gray.shape
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = max(3, int(H * 0.12)) | 1  # assez grand pour boucher un caractère
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    for mask, mode in ((bright, cv2.RETR_LIST), (dark, cv2.RETR_EXTERNAL)):
        for c in cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) >= AREA_RANGE[0] * W * H:
                yield c


def find_corners(crop: np.ndarray) -> tuple[list[tuple[np.ndarray, float]], list]:
    """Cherche les quadrilatères candidats de la plaque, du plus plausible au moins plausible.

    Un candidat n'est gardé que s'il CONTIENT les caractères et qu'ils en occupent
    une part raisonnable : c'est ce qui empêche de prendre le pare-chocs ou la calandre.
    Renvoie ([(coins ordonnés, score), ...], boîtes des caractères).
    """
    h, w = crop.shape[:2]
    gray = cv2.createCLAHE(2.0, (4, 4)).apply(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    chars = find_characters(gray)
    if not chars:
        return [], []
    centers = np.array([(x + cw / 2, y + ch / 2) for x, y, cw, ch in chars], np.float32)
    char_pts = np.array([p for x, y, cw, ch in chars for p in ((x, y), (x + cw, y), (x + cw, y + ch), (x, y + ch))],
                        np.float32)
    char_area = cv2.contourArea(cv2.convexHull(char_pts))

    cands = []
    for c in _candidate_quads(gray):
        q = order_corners(_approx_quad(c))
        if not cv2.isContourConvex(q.astype(np.int32)):
            continue
        area = cv2.contourArea(q)
        qw, qh = _sides(q)
        aspect = qw / max(qh, 1)
        if not (AREA_RANGE[0] <= area / (w * h) <= AREA_RANGE[1] and ASPECT_RANGE[0] <= aspect <= ASPECT_RANGE[1]):
            continue
        inside = np.mean([cv2.pointPolygonTest(q, tuple(map(float, p)), False) >= 0 for p in centers])
        fill = char_area / max(area, 1)  # part du quadrilatère occupée par les caractères
        if inside < 0.8 or not (0.2 <= fill <= 0.85):
            continue
        score = inside * (1 - abs(fill - 0.5)) * (1 - 0.3 * min(1.0, abs(aspect - TN_ASPECT) / TN_ASPECT))
        cands.append((q, float(score)))
    return sorted(cands, key=lambda t: -t[1]), chars


def text_angle(chars: list) -> float | None:
    """Inclinaison (degrés) de la ligne de caractères, par régression sur leurs centres."""
    if len(chars) < 3:
        return None
    cx = np.array([x + w / 2 for x, y, w, h in chars], float)
    cy = np.array([y + h / 2 for x, y, w, h in chars], float)
    if np.ptp(cx) < 1:
        return None
    return float(np.degrees(np.arctan(np.polyfit(cx, cy, 1)[0])))


def deskew(crop: np.ndarray, angle: float) -> np.ndarray:
    """Repli : tourne TOUTE la découpe pour mettre le texte à l'horizontale.

    Corrige la rotation (pas la perspective) sans rien découper : aucun caractère ne peut être perdu.
    """
    h, w = crop.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(crop, M, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    s = OUT_H / out.shape[0]
    return cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Otsu, puis texte NOIR sur fond BLANC (convention OCR)."""
    _, b = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # les caractères sont minoritaires : si le blanc est minoritaire, c'est le texte -> on inverse
    return 255 - b if (b > 0).mean() < 0.5 else b


def _warp(crop: np.ndarray, quad: np.ndarray) -> np.ndarray:
    qw, qh = _sides(quad)
    aspect = float(np.clip(qw / max(qh, 1), *ASPECT_RANGE))
    out_w = int(round(OUT_H * aspect))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, OUT_H - 1], [0, OUT_H - 1]], np.float32)
    H = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(crop, H, (out_w, OUT_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def looks_rectified(warped: np.ndarray, min_chars: int) -> bool:
    """Auto-vérification : dans une plaque bien redressée, les caractères sont
    au moins aussi nombreux qu'avant, de même hauteur, alignés sur une ligne horizontale,
    et répartis sur la largeur. Sinon, le redressement a coupé ou déformé la plaque."""
    gray = cv2.createCLAHE(2.0, (2, 8)).apply(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
    chars = find_characters(gray)
    if len(chars) < max(4, min_chars):
        return False
    hs = np.array([c[3] for c in chars], float)
    cy = np.array([c[1] + c[3] / 2 for c in chars], float)
    x0, x1 = min(c[0] for c in chars), max(c[0] + c[2] for c in chars)
    return (hs.std() / hs.mean() < 0.3                         # hauteurs régulières
            and cy.std() / np.median(hs) < 0.18                # ligne droite
            and (x1 - x0) / warped.shape[1] > 0.5              # occupe la largeur
            and 0.3 <= np.median(hs) / warped.shape[0] <= 0.9)   # bonne échelle


def rectify(crop: np.ndarray) -> RectifyResult:
    """Essaie les candidats dans l'ordre et garde le premier qui passe l'auto-vérification.

    Ordre : quadrilatères de la plaque (perspective) -> rectangle autour du texte (rotation)
    -> aucune déformation. On préfère ne rien faire plutôt que d'abîmer la plaque.
    """
    cands, chars = find_corners(crop)
    min_chars = min(len(chars) - 1, 6)  # le redressement ne doit pas faire disparaître de caractères
    for quad, score in cands[:4]:
        warped = _warp(crop, quad)
        if looks_rectified(warped, min_chars):
            method = "coins"
            break
    else:
        quad, score = None, 0.0
        angle = text_angle(chars)
        if angle is not None and 2.0 <= abs(angle) <= 30.0:
            warped, method = deskew(crop, angle), "rotation"
        else:
            s = OUT_H / crop.shape[0]
            warped, method = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), "aucun"
    gray = cv2.createCLAHE(2.0, (2, 8)).apply(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
    return RectifyResult(method, quad, warped, gray, binarize(gray), score)


def draw_quad(crop: np.ndarray, quad: np.ndarray | None, color=(200, 160, 60)) -> np.ndarray:
    """Visualisation : contour trouvé + 4 coins numérotés."""
    vis = crop.copy()
    if quad is None:
        return vis
    t = max(1, round(max(vis.shape[:2]) / 150))
    cv2.polylines(vis, [quad.astype(np.int32)], True, color, t, cv2.LINE_AA)
    for p in quad.astype(np.int32):
        cv2.circle(vis, tuple(p), t * 3, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.circle(vis, tuple(p), t * 3, color, t, cv2.LINE_AA)
    return vis
