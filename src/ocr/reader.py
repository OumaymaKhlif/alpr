"""Phase 6 : lecture des chiffres de la plaque avec EasyOCR."""
from __future__ import annotations

import re  # extraction des groupes de chiffres

import numpy as np  # calculs sur les positions
import torch  # détecte la présence d'un GPU

from src.interfaces import PlateReading  # structure de résultat commune

import cv2  # conversion en niveaux de gris

CUSTOM_MODEL = "plates"  # modèle fine-tuné utilisé ("plates" = version 1)

_readers = {}  # modèles EasyOCR, chargés une seule fois

LATIN = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")  # chiffres arabes -> chiffres latins
ARABIC_LETTERS = re.compile(r"[\u0600-\u06FF]")  # présence de lettres arabes


def get_reader(digits_only: bool):
    """Charge EasyOCR une seule fois par mode (évite de recharger le modèle à chaque plaque)."""
    import easyocr  # import ici : EasyOCR est lourd, on ne le charge que si on s'en sert
    key = "num" if digits_only else "full"  # deux modèles distincts
    if key not in _readers:
        langs = ["en"] if digits_only else ["ar", "en"]  # chiffres : latin seul ; complet : arabe + latin
        _readers[key] = easyocr.Reader(langs, gpu=torch.cuda.is_available())  # GPU si disponible
    return _readers[key]


def read_plate(img: np.ndarray, digits_only: bool = False) -> PlateReading:
    """Image de plaque (BGR) -> groupes de chiffres lus, dans l'ordre de lecture."""
    allow = "0123456789" if digits_only else None  # mode chiffres : on interdit tout autre caractère
    res = get_reader(digits_only).readtext(img, allowlist=allow, detail=1, width_ths=0.1)  # width_ths bas : un morceau par bloc  # [(boîte, texte, confiance), ...]
    if not res:  # rien lu
        return PlateReading("", 0.0, False, "", {"digits": []})
    h = np.median([max(p[1] for p in b) - min(p[1] for p in b) for b, _, _ in res])  # hauteur typique d'un morceau
    items = [(float(np.mean([p[1] for p in b])), float(np.mean([p[0] for p in b])), t, c)
             for b, t, c in res]  # (y centre, x centre, texte, confiance)
    items.sort(key=lambda i: (round(i[0] / max(h, 1)), i[1]))  # lignes de haut en bas, puis gauche à droite
    raw = " ".join(i[2] for i in items)  # texte brut, tel que lu par l'OCR
    groups, confs = [], []  # groupes de chiffres et confiances correspondantes
    for _, _, t, c in items:
        t = t.translate(LATIN)  # les plaques tunisiennes n'ont que des chiffres latins
        found = re.findall(r"\d+", t)  # groupes de chiffres de ce morceau
        if ARABIC_LETTERS.search(t):  # morceau avec lettres arabes : EasyOCR le renvoie de droite à gauche
            found = found[::-1]  # on remet les groupes de gauche à droite
        if found:  # on ignore les morceaux sans chiffre (mot arabe)
            groups += found
            confs.append(c)
    conf = float(np.mean(confs)) if confs else 0.0  # confiance sur les chiffres seulement
    return PlateReading(" ".join(groups), conf, False, raw, {"digits": groups})  # validation : phase 7

def get_custom_reader():
    """Charge le modèle fine-tuné (fichiers 'plates' dans ~/.EasyOCR), une seule fois."""
    if "custom" not in _readers:
        import easyocr  # import ici : EasyOCR est lourd
        _readers["custom"] = easyocr.Reader(["en"], recog_network=CUSTOM_MODEL, gpu=torch.cuda.is_available())  # modèle fine-tuné
    return _readers["custom"]


def read_plate_custom(img: np.ndarray) -> PlateReading:
    """Plaque redressée -> chiffres lus par le modèle fine-tuné (toute la plaque lue comme une seule ligne)."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # entraîné en niveaux de gris
    res = get_custom_reader().recognize(gray, detail=1)  # sans boîtes : l'image entière = une ligne, comme à l'entraînement
    if not res:  # rien lu
        return PlateReading("", 0.0, False, "", {"digits": []})
    _, text, conf = res[0]  # texte lu et confiance
    groups = re.findall(r"\d+", text)  # groupes de chiffres (le modèle n'en produit que)
    return PlateReading(" ".join(groups), float(conf), False, text, {"digits": groups})  # validation : phase 7