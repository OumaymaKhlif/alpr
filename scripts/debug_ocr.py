import torch  # noqa: F401  # importé en premier (évite l'erreur DLL sous Windows)
import sys  # arguments
import cv2  # lecture d'image

sys.path.insert(0, ".")  # permet d'importer src/
from src.detection.plate_detector import PlateDetector  # détection voiture -> plaque
from src.plate_preprocessing.rectify import rectify  # redressement
from src.ocr.reader import get_reader  # modèle EasyOCR (mode complet)

img = cv2.imread(sys.argv[1])  # image donnée en argument
res = PlateDetector().detect(img)  # détecte la plaque
rr = rectify(res.plates[0].crop(res.image, pad=0.15))  # plaque redressée
for b, t, c in get_reader(False).readtext(rr.warped, detail=1, width_ths=0.1):  # width_ths bas : pas de fusion des blocs  # chaque morceau lu
    print(int(b[0][0]), int(b[2][0]), repr(t), round(c, 2))  # x gauche, x droite, texte, confiance