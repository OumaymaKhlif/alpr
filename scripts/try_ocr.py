"""Teste l'OCR sur une image : 4 variantes de la plaque x 2 modes de lecture.
Usage : python scripts/try_ocr.py chemin/image.jpg"""
from __future__ import annotations

import torch  # noqa: F401  # importé en premier (évite l'erreur DLL sous Windows)
import sys  # arguments et chemins
from pathlib import Path  # chemins portables

import cv2  # lecture d'image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # permet d'importer src/

from src.detection.plate_detector import PlateDetector  # noqa: E402  # détection voiture -> plaque
from src.enhancement.enhance import Enhancer  # noqa: E402  # amélioration de l'image entière
from src.enhancement.sharpen import sharpen_plate  # noqa: E402  # netteté (phase 5)
from src.ocr.reader import read_plate  # noqa: E402  # OCR (phase 6)
from src.plate_preprocessing.rectify import rectify  # noqa: E402  # redressement (phase 4)

img = cv2.imread(sys.argv[1])  # image donnée en argument
if img is None:
    sys.exit("Erreur : image introuvable ou illisible")

det = PlateDetector()  # détecteur voiture -> plaque
res = det.detect(img)  # détection sur l'image brute
if not res.plates:  # rien trouvé : on améliore l'image entière puis on relance
    res = det.detect(Enhancer()(img, mode="adaptive").image)
print("Plaques détectées :", len(res.plates))

for i, p in enumerate(res.plates, 1):  # chaque plaque trouvée
    rr = rectify(p.crop(res.image, pad=0.15))  # redressement + gris + binaire
    variants = {"couleur": rr.warped, "gris": rr.gray, "binaire": rr.binary,
                "netteté": sharpen_plate(rr.warped, True)}  # netteté forcée pour la comparer
    for name, im in variants.items():  # chaque variante
        for digits_only in (False, True):  # mode complet puis mode chiffres seuls
            r = read_plate(im, digits_only)  # lecture
            mode = "chiffres" if digits_only else "complet"  # nom du mode
            print(f"plaque {i} | {name:8s} | {mode:8s} -> {r.extras['digits']}  conf {r.confidence:.2f}")