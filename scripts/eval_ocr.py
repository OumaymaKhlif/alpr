"""Phase 6/8 : taux de lecture correcte et CER, par variante de plaque, sur plaques nettes puis floutées.
Usage : python scripts/eval_ocr.py   (après annotate_ocr_gt.py)"""
from __future__ import annotations

import torch  # noqa: F401  # importé en premier (évite l'erreur DLL sous Windows)
import sys  # chemin d'import
from pathlib import Path  # chemins portables

import cv2  # lecture et flou
import pandas as pd  # tableaux de résultats

ROOT = Path(__file__).resolve().parents[1]  # racine du projet
sys.path.insert(0, str(ROOT))  # permet d'importer src/

from src.detection.plate_detector import PlateDetector  # noqa: E402  # détection voiture -> plaque
from src.enhancement.sharpen import sharpen_plate  # noqa: E402  # netteté (phase 5)
from src.ocr.reader import read_plate, read_plate_custom  # noqa: E402  # OCR d'origine et OCR fine-tuné
from src.plate_preprocessing.rectify import rectify  # noqa: E402  # redressement (phase 4)

from src.ocr.best import read_best  # noqa: E402  # lecture avec secours
from src.ocr.validate import is_valid_format  # noqa: E402  # contrôle du format

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"  # images
CONDITIONS = {"net": 0.0, "flou moyen": 2.0}  # flou ajouté (pixels à l'échelle 64 px de haut)


def edit_distance(a: str, b: str) -> int:
    """Distance de Levenshtein : nombre minimal d'insertions, suppressions, substitutions."""
    prev = list(range(len(b) + 1))  # ligne précédente du tableau
    for i, ca in enumerate(a, 1):
        cur = [i]  # nouvelle ligne
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))  # coût minimal
        prev = cur
    return prev[-1]


if __name__ == "__main__":
    gt = pd.read_csv(ROOT / "results/metrics/ocr_ground_truth.csv", dtype=str).fillna("")  # vérité terrain
    gt = gt[gt.truth != ""]  # on écarte les plaques illisibles
    print(f"{len(gt)} plaques annotées")
    det = PlateDetector()  # charge les modèles YOLO
    rows = []  # une ligne par plaque, condition et variante
    for f, truth in zip(gt.file, gt.truth):
        img = cv2.imread(str(DATA / "test" / f))  # lit l'image
        res = det.detect(img)  # même détection que pour l'annotation
        if not res.plates:
            continue
        crop = res.plates[0].crop(res.image, pad=0.15)  # même crop
        true_groups = truth.split()  # groupes de chiffres attendus
        for cond, k in CONDITIONS.items():  # plaque nette puis floutée
            sigma = k * crop.shape[0] / 64  # flou relatif à la taille du crop
            c = cv2.GaussianBlur(crop, (0, 0), sigma) if sigma > 0 else crop  # plaque dégradée ou intacte
            rr = rectify(c)  # redressement + gris + binaire
            variants = {"couleur": rr.warped, "gris": rr.gray, "binaire": rr.binary,
                        "netteté": sharpen_plate(rr.warped, True)}  # netteté forcée pour la comparer
            readers = [(n, im, read_plate) for n, im in variants.items()]  # EasyOCR d'origine, 4 variantes
            readers.append(("fine-tuné", rr.warped, read_plate_custom))  # modèle fine-tuné, plaque redressée
            readers.append(("fine-tuné + secours", rr.warped, read_best))  # lecture avec secours (phase 7)
            for name, im, fn in readers:
                pred = fn(im).extras["digits"]  # groupes de chiffres lus
                t, p = "".join(true_groups), "".join(pred)  # chiffres collés pour le CER
                rows.append(dict(file=f, condition=cond, variante=name, vrai=truth, lu=" ".join(pred),
                                 correct=pred == true_groups, valide=is_valid_format(pred), cer=edit_distance(t, p) / max(len(t), 1)))
    df = pd.DataFrame(rows)  # tableau complet
    df.to_csv(ROOT / "results/metrics/ocr_details.csv", index=False)  # détail par plaque
    s = df.groupby(["condition", "variante"]).agg(correct_pct=("correct", "mean"), cer_pct=("cer", "mean"), valide_pct=("valide", "mean")) * 100
    s = s.round(1)  # résumé en pourcentages
    s.to_csv(ROOT / "results/metrics/ocr_summary.csv")  # résumé pour le rapport
    print(s)  # affiche le résumé