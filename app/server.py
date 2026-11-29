"""Site de test du pipeline ALPR : chaque étape est visible.

Lancement (depuis la racine du projet) :
    python -m uvicorn app.server:app --port 8000
puis ouvrir http://localhost:8000
"""
from __future__ import annotations

import base64
import time
from pathlib import Path
import torch
import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from src.detection.plate_detector import PlateDetector
from src.detection.vehicle_detector import LABELS_FR, VehicleDetector
from src.enhancement.enhance import Enhancer
from src.plate_preprocessing.rectify import draw_quad, rectify
from src.utils.viz import ACCENT, draw_box

from src.enhancement.quality import check_plate_quality  # contrôle de qualité de la plaque

from src.enhancement.sharpen import sharpen_plate  # netteté (phase 5)

from src.ocr.best import read_best  # lecture OCR avec secours

from src.pipeline.alpr import CONF_MIN  # seuil de fiabilité de la lecture

from src.ocr.category import read_category  # catégorie de la plaque (mot arabe)

METHOD_LABEL = {"coins": "perspective corrigée (4 coins)", "rotation": "rotation corrigée",
                "aucun": "déjà droite, laissée telle quelle"}

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"
DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"
MAX_SIDE = 1920  # au-delà, l'image est réduite (temps de traitement, poids des réponses)

app = FastAPI(title="ALPR Tunisie")
enhancer = Enhancer()
detector = PlateDetector(vehicle_detector=VehicleDetector("yolo11s.pt"))
# Échauffement : la 1re inférence initialise CUDA (~5 s) ; on la fait au démarrage, pas au 1er clic.
_warm = np.zeros((480, 640, 3), np.uint8)
detector.detect(_warm)
detector.detect_in_crop(_warm)
read_best(np.zeros((110, 330, 3), np.uint8))  # charge les modèles OCR au démarrage (pas au 1er clic)


def b64(img: np.ndarray, max_side: int = 1100, quality: int = 85) -> str:
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def run_pipeline(image: np.ndarray) -> dict:
    s = min(1.0, MAX_SIDE / max(image.shape[:2]))
    if s < 1:
        image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    
    timings = {}

    t = time.perf_counter()
    res = detector.detect(image)                  # détection d'abord, sur l'image brute
    timings["detection"] = time.perf_counter() - t

    t = time.perf_counter()
    enh = enhancer(image, mode="none")            # diagnostic seul (rapide), image inchangée
    if not res.plates:                            # aucune plaque : image probablement difficile
        enh = enhancer(image, mode="adaptive")    # on améliore l'image entière
        res = detector.detect(enh.image)          # et on relance la détection
        print("aucune plaque sur l'image brute -> image améliorée, détection relancée")  # trace console
    timings["amelioration"] = time.perf_counter() - t


    vres = res.vehicles
    vehicles_vis = VehicleDetector.draw(vres)
    plates = []
    t = time.perf_counter()
    ocr_time = 0.0                                # temps cumulé de l'OCR
    for i, p in enumerate(res.plates):
        car = p.vehicle.crop(res.image).copy()
        vx1, vy1 = p.vehicle.box[:2]
        draw_box(car, (p.box[0] - vx1, p.box[1] - vy1, p.box[2] - vx1, p.box[3] - vy1),
                 f"plaque {p.confidence:.2f}", ACCENT)
        crop = p.crop(res.image, pad=0.15)        # plaque découpée
        q = check_plate_quality(crop)             # contrôle de qualité de la plaque
        if not q.ok:                              # mauvaise qualité : on améliore le crop seulement
            crop = enhancer(crop, mode="adaptive").image
        print(f"plaque {i + 1} : {q} -> " + ("OK, lecture directe" if q.ok else "améliorée (" + ", ".join(q.reasons) + ")"))  # trace console
        rr = rectify(crop)                        # redressement

        blurry = "flou" in q.reasons                # plaque jugée floue sur le crop brut
        sharp = sharpen_plate(rr.warped, blurry)    # netteté appliquée seulement si floue
        t0 = time.perf_counter()                  # chronomètre de l'OCR
        reading = read_best(rr.warped)            # OCR fine-tuné avec secours + validation du format
        cat = read_category(rr.warped)            # catégorie estimée : (mot, description, similarité) ou None
        g = reading.extras["digits"]              # groupes de chiffres lus
        shown = f"{g[0]} {cat[0]} {g[1]}" if cat and len(g) == 2 else reading.text   # plaque complète
        ocr_time += time.perf_counter() - t0

        plates.append(dict(
            index=i + 1, confidence=round(p.confidence, 3),
            vehicle=LABELS_FR[p.vehicle.cls], vehicle_confidence=round(p.vehicle.confidence, 3),
            size=f"{p.box[2] - p.box[0]} x {p.box[3] - p.box[1]} px",
            reading=dict(
                text=reading.text,
                confidence=round(reading.confidence, 3),
                valid=bool(reading.is_valid_format),
                attempt=int(reading.extras.get("attempt", 0)),
                reliable=bool(reading.is_valid_format) and reading.confidence >= CONF_MIN,
                shown=shown, category=cat[1] if cat else "catégorie non lue",
            ),
            vehicle_image=b64(car, 700), plate_image=b64(crop, 500, 92),
            rectification=dict(method=rr.method, label=METHOD_LABEL[rr.method],
                               corners=b64(draw_quad(crop, rr.quad), 500, 92),
                               rectified=b64(rr.warped, 700, 92), gray=b64(rr.gray, 700, 92),
                               binary=b64(rr.binary, 700, 92),
                               sharp=b64(sharp, 700, 92),   # plaque après netteté
                               sharp_info=("appliquée" if blurry else "non nécessaire") + f" · netteté {q.sharpness:.0f}")))
                                # texte sous l'image

    timings["redressement"] = time.perf_counter() - t - ocr_time   # sans l'OCR
    timings["lecture"] = ocr_time                                  # OCR seul
    
    d = enh.diagnosis
    return dict(
        size=f"{image.shape[1]} x {image.shape[0]}",
        timings_ms={k: round(1000 * v) for k, v in timings.items()},
        stages=dict(
            input=b64(image),
            enhancement=dict(image=b64(enh.image), applied=enh.applied or ["aucun (image déjà correcte)"],
                             diagnosis=dict(luminance=round(d.brightness), contraste=round(d.contrast),
                                            bruit=round(d.noise, 1))),
            vehicles=dict(image=b64(vehicles_vis), rotation=vres.rotation,
                          items=[dict(type=LABELS_FR[v.cls], confidence=round(v.confidence, 3))
                                 for v in vres.vehicles]),
            plates=plates,
        ),
    )


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    data = await file.read()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Fichier illisible : envoie une image JPG ou PNG.")
    return run_pipeline(image)


@app.get("/api/samples")
def samples():
    """Quelques images de TEST (jamais vues à l'entraînement) pour essayer rapidement."""
    gt = pd.read_csv(ROOT / "results/metrics/tn_dataset_boxes.csv")
    files = gt[gt.split == "test"].file.sample(12, random_state=7).tolist()
    return [f"/api/sample/{f}" for f in files]


@app.get("/api/sample/{name}")
def sample(name: str, thumb: int = 0):
    path = (DATA / "test" / name).resolve()
    if path.parent != (DATA / "test").resolve() or not path.exists():
        raise HTTPException(404)
    if not thumb:
        return FileResponse(path)
    img = cv2.imread(str(path))
    s = 240 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return Response(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), media_type="image/jpeg")
