"""Phase 6 : OCR des chiffres de la plaque avec EasyOCR."""
from __future__ import annotations

import easyocr  # moteur OCR
import numpy as np  # calcul des positions

from src.interfaces import PlateReading  # structure de résultat commune

""" deux lectures séparées. Une lecture chiffres seulement (fiable), et une lecture arabe à part pour تونس et les lettres. """

_readers = {}  # un modèle par mode, chargé une seule fois

"""charge EasyOCR une seule fois pour éviter de recharger le modèle à chaque lecture."""
def get_reader(digits_only: bool):
    key = "num" if digits_only else "full"  # deux modèles distincts
    if key not in _readers:
        langs = ["en"] if digits_only else ["ar", "en"]  # chiffres : latin seul ; complet : arabe + latin
        _readers[key] = easyocr.Reader(langs, gpu=True)  # gpu=False sans GPU
    return _readers[key]

""" reçoit l'image de la plaque et lance la reconnaissance OCR."""
def read_plate(img: np.ndarray, digits_only: bool = True) -> PlateReading:  # chiffres par défaut
    allow = "0123456789" if digits_only else None  # restriction aux chiffres seulement en mode chiffres
    res = get_reader(digits_only).readtext(img, allowlist=allow, detail=1)  # lecture  # [(boîte, texte, confiance), ...]
    if not res:  # rien lu
        return PlateReading("", 0.0, False, "")
    # position verticale puis horizontale de chaque morceau de texte
    # Remettre les chiffres dans le bon ordre de lecture, surtout lorsque la plaque contient deux lignes.
    items = [(float(np.mean([p[1] for p in b])), float(np.mean([p[0] for p in b])), t, c) for b, t, c in res]
    h = np.median([max(p[1] for p in b) - min(p[1] for p in b) for b, _, _ in res])  # hauteur typique d'un chiffre pour distinguer les lignes.
    items.sort(key=lambda i: (round(i[0] / max(h, 1)), i[1]))  # Tri des chiffres : lignes de haut en bas, puis gauche à droite
    raw = " ".join(i[2] for i in items)  # texte brut, morceaux séparés par un espace
    conf = float(np.mean([i[3] for i in items]))  # confiance moyenne
    return PlateReading(raw, conf, False, raw)  # la validation tunisienne viendra en phase 7