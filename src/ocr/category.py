"""Catégorie de la plaque (mot arabe central) : texte lu par l'OCR rapproché de la liste fermée des catégories."""
from __future__ import annotations

import difflib  # similarité entre deux textes
import re  # nettoyage et détection des lettres arabes

import numpy as np  # positions des morceaux lus

import cv2  # variantes de l'image

CATEGORIES = {  # mot écrit sur la plaque -> catégorie
    "تونس": "Série normale", "ن.ت": "Régime suspensif", "د.ن": "Motocyclettes",
    "ج.ف": "Tracteurs agricoles", "ع.م": "Véhicules remorqués", "أ.ف": "Appareils agricoles",
    "م.خ": "Engins spéciaux", "ع.ع": "Véhicules d'essai", "س.د": "Corps diplomatique",
    "ب.د": "Mission diplomatique", "ر.ب.د": "Chef de mission diplomatique",
    "م.أ.ف": "Personnel administratif et technique diplomatique", "س.ق": "Corps consulaire",
    "ث.ق": "Mission consulaire", "الحرس الوطني": "Garde nationale", "شرطة المرور": "Police de la circulation",
    "الحماية المدنية": "Protection civile", "الديوانة": "Douane", "الأمن الوطني": "Sûreté nationale",
    "الشرطة": "Police",
}
ARABIC = re.compile(r"[\u0600-\u06FF]")  # lettres arabes
DIGITS = re.compile(r"[\d\u0660-\u0669\u06F0-\u06F9]")  # chiffres latins et arabes


def _arabic_words(text: str) -> str:
    """Garde seulement les mots arabes d'un morceau lu (retire les chiffres collés au mot)."""
    return " ".join(w for w in DIGITS.sub(" ", text).split() if ARABIC.search(w))

def _norm(text: str) -> str:
    text = re.sub(r"[\s.\-·]", "", text)  # on retire espaces et points
    return re.sub("[أإآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")  # variantes d'une même lettre


def match_category(text: str, min_ratio: float = 0.6):
    """Texte lu -> (mot, catégorie, similarité), ou None si rien ne ressemble assez."""
    t = _norm(text)
    if not t:  # rien lu
        return None
    best = max(CATEGORIES, key=lambda c: difflib.SequenceMatcher(None, t, _norm(c)).ratio())  # catégorie la plus proche
    ratio = difflib.SequenceMatcher(None, t, _norm(best)).ratio()
    return (best, CATEGORIES[best], round(ratio, 2)) if ratio >= min_ratio else None  # trop différent : on ne devine pas


def _variants(plate: np.ndarray):
    """Variantes de la plaque essayées pour lire le mot arabe (la 1re est la plaque telle quelle)."""
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if plate.ndim == 3 else plate
    big = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)  # agrandie 2 fois
    yield plate  # 1. telle quelle
    yield 255 - gray  # 2. inversée : texte sombre sur fond clair, comme les textes d'entraînement d'EasyOCR
    yield 255 - big  # 3. inversée et agrandie
    yield big  # 4. grise et agrandie


def _read_once(img: np.ndarray, reader):
    frags = reader.readtext(img, detail=1, width_ths=0.1)  # un morceau par bloc de la plaque
    words = [(float(np.mean([p[0] for p in b])), _arabic_words(t)) for b, t, _ in frags
             if _arabic_words(t)]  # mots arabes de chaque morceau, même si des chiffres y sont collés
    text = " ".join(t for _, t in sorted(words, reverse=True))  # lecture arabe : de droite à gauche
    return match_category(text)


def read_category(plate: np.ndarray, reader=None, n_variants: int = 4, stop_ratio: float = 0.75):
    """Plaque redressée -> (mot, catégorie, similarité) ou None. Essaie plusieurs variantes de l'image,
    s'arrête dès qu'une lecture ressemble assez à une catégorie (similarité >= stop_ratio)."""
    if reader is None:
        from src.ocr.reader import get_reader  # import ici : charge EasyOCR
        reader = get_reader(False)
    best = None  # meilleure correspondance trouvée
    for k, img in enumerate(_variants(plate)):
        if k >= n_variants:
            break
        m = _read_once(img, reader)
        if m and (best is None or m[2] > best[2]):
            best = m
        if best and best[2] >= stop_ratio:  # assez sûr : on s'arrête
            break
    return best