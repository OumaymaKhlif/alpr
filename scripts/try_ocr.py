"""Usage : python scripts/try_ocr.py chemin/image.jpg"""
import sys  # arguments et chemins
from pathlib import Path  # chemins portables

import cv2  # lecture d'image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # permet d'importer src/

from src.detection.plate_detector import PlateDetector  # détection voiture -> plaque
from src.enhancement.sharpen import sharpen_plate  # netteté (phase 5)
from src.ocr.reader import read_plate  # OCR (phase 6)
from src.plate_preprocessing.rectify import rectify  # redressement (phase 4)
"""
img = cv2.imread(sys.argv[1])  # image donnée en argument
res = PlateDetector().detect(img)  # détecte voiture + plaque
for i, p in enumerate(res.plates, 1):  # pour chaque plaque trouvée
    rr = rectify(p.crop(res.image, pad=0.15))  # redresse + gris + binaire
    sharp = sharpen_plate(rr.warped, force=True).image  # version avec netteté forcée
    for name, im in [("couleur", rr.warped), ("gris", rr.gray), ("binaire", rr.binary), ("netteté", sharp)]:
        r = read_plate(im)  # lit la variante
        print(f"plaque {i} | {name:8s} -> {r.text!r} (confiance {r.confidence:.2f})")  # résultat
"""
img = cv2.imread(sys.argv[1])

if img is None:
    print("Erreur : image introuvable ou illisible")
    sys.exit(1)

print("Image chargée :", img.shape)

from src.enhancement.enhance import Enhancer  # amélioration adaptative (phase 1)

det = PlateDetector()  # détecteur voiture -> plaque (cascade)
res = det.detect(img)  # 1) détection sur l'image brute
if not res.plates:  # 2) rien trouvé : on améliore l'image entière
    res = det.detect(Enhancer()(img, mode="adaptive").image)  # puis on relance la détection

print("Nombre de plaques détectées :", len(res.plates))

if not res.plates:
    print("Aucune plaque détectée par YOLO.")

for i, p in enumerate(res.plates, 1):
    rr = rectify(p.crop(res.image, pad=0.15))
    sharp = sharpen_plate(rr.warped, force=True).image

    for name, im in [
        ("couleur", rr.warped),
        ("gris", rr.gray),
        ("binaire", rr.binary),
        ("netteté", sharp)
    ]:
        r = read_plate(im, digits_only=False)  # lecture complète : le mot arabe reste du texte
        import re  # extraction des chiffres
        groups = re.findall(r"\d+", r.text)  # groupes de chiffres (le mot arabe est ignoré)
        print(f"plaque {i} | {name:8s} -> brut {r.text!r} | chiffres {groups}")  # brut et chiffres extraits
        print(f"plaque {i} | {name:8s} -> {r.text!r} "
              f"(confiance {r.confidence:.2f})")