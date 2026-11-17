"""Vérifie que l'environnement est prêt : GPU, PyTorch, OpenCV, YOLO.

Usage : python scripts/check_env.py
"""
import sys
import time

import cv2
import numpy as np
import torch

print(f"Python      : {sys.version.split()[0]}")
print(f"PyTorch     : {torch.__version__}")
print(f"OpenCV      : {cv2.__version__}")
print(f"CUDA dispo  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU         : {p.name} ({p.total_memory / 1024**3:.1f} Go)")

from ultralytics import YOLO  # noqa: E402
import ultralytics  # noqa: E402

print(f"Ultralytics : {ultralytics.__version__}")

# Test d'inférence YOLO sur une image factice (télécharge yolo11n.pt la 1re fois)
model = YOLO("models/weights/yolo11n.pt")
img = np.zeros((640, 640, 3), dtype=np.uint8)
device = 0 if torch.cuda.is_available() else "cpu"
model.predict(img, device=device, verbose=False)  # échauffement
t = time.perf_counter()
for _ in range(20):
    model.predict(img, device=device, verbose=False)
fps = 20 / (time.perf_counter() - t)
print(f"YOLO11n     : {fps:.0f} FPS sur {'GPU' if device == 0 else 'CPU'} (640x640)")
print("\nEnvironnement OK")
