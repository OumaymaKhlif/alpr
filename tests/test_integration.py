"""Tests du système complet avec les vrais modèles (ignorés si les modèles ne sont pas installés)."""
from pathlib import Path  # chemins portables

import numpy as np  # images synthétiques
import pytest  # framework de test

ROOT = Path(__file__).resolve().parents[1]
MODELS_OK = (ROOT / "models/weights/plate_yolo11s_crops_640.pt").exists() and \
    (Path.home() / ".EasyOCR/model/plates.pth").exists()  # modèles de plaques et d'OCR présents ?
pytestmark = pytest.mark.skipif(not MODELS_OK, reason="modèles non installés")


@pytest.fixture(scope="module")
def pipeline():
    from src.pipeline.alpr import ALPR  # chargement des vrais modèles (une seule fois)
    return ALPR()


def test_blank_image_returns_no_plate(pipeline):
    assert pipeline.run(np.zeros((480, 640, 3), np.uint8)) == []  # scène vide : aucune plaque, pas d'erreur


def test_tiny_image_does_not_crash(pipeline):
    pipeline.run(np.full((32, 32, 3), 128, np.uint8))  # image minuscule : ne doit pas planter


def test_real_test_image_gives_plate_with_digits_only(pipeline):
    import cv2  # lecture de l'image
    import pandas as pd  # lecture de la vérité terrain
    gt = pd.read_csv(ROOT / "results/metrics/ocr_ground_truth.csv", dtype=str).fillna("")
    f = gt[gt.truth != ""].file.iloc[0]  # première image de test annotée
    img = cv2.imread(str(ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset/test" / f))
    r = pipeline.run(img)
    assert len(r) >= 1  # une plaque est trouvée
    assert all(set(p.text) <= set("0123456789 ") for p in r)  # le texte ne contient que chiffres et espaces