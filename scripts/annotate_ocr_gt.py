"""Vérité terrain OCR : tu tapes les chiffres de chaque plaque de test, DANS la fenêtre d'image.
Usage : python scripts/annotate_ocr_gt.py
Touches : chiffres + espace (groupes séparés, ex. 179 911) ; Retour arrière = corriger ;
          Entrée = valider (vide = plaque illisible, ignorée) ; Échap = quitter (reprise possible)."""
from __future__ import annotations

import torch  # noqa: F401  # importé en premier (évite l'erreur DLL sous Windows)
import csv  # écriture du fichier de résultats
import sys  # chemin d'import
from pathlib import Path  # chemins portables

import cv2  # lecture et affichage des images
import numpy as np  # fond blanc du cadre
import pandas as pd  # lecture des CSV

ROOT = Path(__file__).resolve().parents[1]  # racine du projet
sys.path.insert(0, str(ROOT))  # permet d'importer src/

from src.detection.plate_detector import PlateDetector  # noqa: E402  # détecteur voiture -> plaque

DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"  # images
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"  # "test" (évaluation) ou "train" (fine-tuning)
OUT = ROOT / f"results/metrics/ocr_ground_truth{'' if SPLIT == 'test' else '_' + SPLIT}.csv"  # un fichier par jeu
W = 700  # largeur fixe de la fenêtre (la plaque entre toujours en entier)


def ask(crop: np.ndarray, info: str):
    """Affiche la plaque et lit la saisie au clavier dans la fenêtre. None = quitter."""
    h, w = crop.shape[:2]  # taille du crop
    s = min(W / w, 300 / h)  # échelle : largeur max 700 px, hauteur max 300 px
    plate = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)  # plaque à la bonne taille
    text = ""  # chiffres tapés
    while True:
        canvas = np.full((plate.shape[0] + 90, W, 3), 255, np.uint8)  # fond blanc sous la plaque
        canvas[:plate.shape[0], :plate.shape[1]] = plate  # plaque en haut
        cv2.putText(canvas, info, (10, plate.shape[0] + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1)  # progression
        cv2.putText(canvas, text + "_", (10, plate.shape[0] + 75), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)  # saisie
        cv2.imshow("plaque", canvas)  # affiche
        k = cv2.waitKey(0) & 0xFF  # attend une touche (la fenêtre ne se bloque plus)
        if k == 13:  # Entrée : valider
            return " ".join(text.split())  # espaces nettoyés
        if k == 27:  # Échap : quitter
            return None
        if k == 8:  # Retour arrière : efface le dernier caractère
            text = text[:-1]
        elif chr(k) in "0123456789 ":  # chiffre ou espace
            text += chr(k)


if __name__ == "__main__":
    gt = pd.read_csv(ROOT / "results/metrics/tn_dataset_boxes.csv")  # liste des images
    files = gt[gt.split == SPLIT].file.tolist()  # images du jeu choisi 
    done = set(pd.read_csv(OUT).file) if OUT.exists() else set()  # déjà annotées (reprise possible)
    new_file = not OUT.exists()  # faut-il écrire l'en-tête ?
    det = PlateDetector()  # charge les modèles YOLO
    with open(OUT, "a", newline="", encoding="utf-8") as fh:  # ajout ligne par ligne (rien n'est perdu)
        w = csv.writer(fh)  # écrivain CSV
        if new_file:
            w.writerow(["file", "truth"])  # en-tête
        for k, f in enumerate(files, 1):  # chaque image de test
            if f in done:  # déjà faite : on saute
                continue
            img = cv2.imread(str(DATA / SPLIT / f))  # lit l'image du jeu choisi  
            if img is None:
                continue
            res = det.detect(img)  # détecte voiture + plaque
            if not res.plates:  # aucune plaque détectée : rien à annoter
                continue
            crop = res.plates[0].crop(res.image, pad=0.15)  # même crop que dans les scripts d'évaluation
            txt = ask(crop, f"[{k}/{len(files)}] {f}")  # saisie dans la fenêtre
            if txt is None:  # Échap : on quitte
                break
            w.writerow([f, txt])  # enregistre (vide = plaque illisible, ignorée à l'évaluation)
            fh.flush()  # écrit tout de suite sur le disque
    cv2.destroyAllWindows()  # ferme la fenêtre