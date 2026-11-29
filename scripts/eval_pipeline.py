"""Phase 8 : évaluation de bout en bout (image -> matricule) et robustesse (flou, nuit, plaque masquée).
Usage : python scripts/eval_pipeline.py   (après annotate_ocr_gt.py test)"""
from __future__ import annotations

import torch  # noqa: F401  # importé en premier (évite l'erreur DLL sous Windows)
import sys  # chemin d'import
import time  # mesure du temps par image
from pathlib import Path  # chemins portables

import cv2  # lecture et dégradation d'images
import numpy as np  # bruit aléatoire
import pandas as pd  # tableaux de résultats

ROOT = Path(__file__).resolve().parents[1]  # racine du projet
sys.path.insert(0, str(ROOT))  # permet d'importer src/

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"  # images
rng = np.random.default_rng(0)  # graine fixe : résultats reproductibles


def same(img, box=None):
    return img  # image propre


def blur(img, box=None):
    return cv2.GaussianBlur(img, (0, 0), 0.003 * max(img.shape[:2]))  # flou proportionnel à la taille de l'image


def dark(img, box=None):
    out = cv2.convertScaleAbs(img, alpha=0.3, beta=0)  # image assombrie (30 % de la luminosité)
    return np.clip(out.astype(np.float32) + rng.normal(0, 6, out.shape), 0, 255).astype(np.uint8)  # + bruit de capteur

def lowres(img, box=None):
    return cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # image à demi-résolution : plaque 2 fois plus petite

def lowres30(img, box=None):
    return cv2.resize(img, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)  # image à 30 % : plaque environ 3 fois plus petite

def occlude(img, box):
    x1, y1, x2, y2 = box  # boîte de la plaque détectée sur l'image propre
    out = img.copy()  # on ne modifie pas l'original
    out[y1:y2, int(x2 - 0.15 * (x2 - x1)):x2] = 90  # cache les 15 % de droite de la plaque (gris)
    return out


CONDITIONS = {"net": (same, False), "flou": (blur, False), "nuit": (dark, False), "basse résolution": (lowres, False), "très basse résolution": (lowres30, False),
              "plaque masquée": (occlude, True)}  # (dégradation, a besoin de la boîte de la plaque)


def best_plate(results):
    return max(results, key=lambda r: r.plate_confidence) if results else None  # plaque la plus sûre de l'image


def evaluate(alpr, items):
    """items : liste de (fichier, image, texte attendu). Renvoie une ligne par image et condition."""
    rows = []  # résultats détaillés
    for f, img, truth in items:
        base = base_img = None  # plaque et image de référence (condition « net »)
        for cond, (fn, needs_box) in CONDITIONS.items():
            if needs_box:
                if base is None:  # pas de plaque trouvée sur l'image propre : on ne peut pas la masquer
                    continue
                variant = fn(base_img, tuple(int(v) for v in base.box))  # masque appliqué dans le repère du détecteur
            else:
                variant = fn(img)
            t = time.perf_counter()
            results = alpr.run(variant)  # pipeline complet
            ms = 1000 * (time.perf_counter() - t)
            best = best_plate(results)
            if cond == "net":
                base, base_img = best, alpr.last_image  # mémorise la référence pour le masquage
            ok = best is not None and best.text == truth  # lecture exacte ?
            valid = best is not None and best.valid  # format tunisien valide ?
            rows.append(dict(file=f, condition=cond, detectee=best is not None, correct=ok,
                             valide=valid, faux_valide=valid and not ok, ms=ms,
                             conf=best.confidence if best else 0.0))  # confiance de l'OCR, pour choisir un seuil de rejet
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.pipeline.alpr import ALPR  # import ici : charge torch et les modèles

    gt = pd.read_csv(ROOT / "results/metrics/ocr_ground_truth.csv", dtype=str).fillna("")  # vérité terrain
    gt = gt[gt.truth != ""]  # on écarte les plaques illisibles
    items = [(f, cv2.imread(str(DATA / "test" / f)), " ".join(t.split())) for f, t in zip(gt.file, gt.truth)]
    alpr = ALPR()  # pipeline complet
    alpr.run(items[0][1])  # échauffement (chargement des modèles) hors mesure du temps
    df = evaluate(alpr, items)  # évaluation
    df.to_csv(ROOT / "results/metrics/pipeline_details.csv", index=False)  # détail par image
    s = df.groupby("condition", sort=False).agg(n=("correct", "size"), detectee=("detectee", "mean"),
                                                correct=("correct", "mean"), valide=("valide", "mean"),
                                                faux_valide=("faux_valide", "mean"), ms=("ms", "mean"))
    s[["detectee", "correct", "valide", "faux_valide"]] *= 100  # pourcentages
    s = s.round(1)
    s.to_csv(ROOT / "results/metrics/pipeline_summary.csv")  # résumé pour le rapport
    print(s)