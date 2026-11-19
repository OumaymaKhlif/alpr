"""Crée data/colab/alpr_plates.zip pour entraîner sur Google Colab.

Les images sont réduites à 1280 px max (l'entraînement n'utilise jamais plus) ;
les labels YOLO, normalisés, restent valides tels quels.

Usage : python scripts/pack_for_colab.py
"""
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/processed"
OUT = ROOT / "data/colab/alpr_plates.zip"
MAX_SIDE = 1280

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_STORED) as z:
        for ds in ("plates_in_vehicle", "plates_full"):
            for f in sorted((SRC / ds).rglob("*")):
                if not f.is_file() or f.name == "data.yaml":
                    continue
                arc = f"{ds}/{f.relative_to(SRC / ds).as_posix()}"
                if f.suffix.lower() == ".jpg":
                    img = cv2.imread(str(f))
                    s = MAX_SIDE / max(img.shape[:2])
                    if s < 1:
                        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                    # qualité 85 : perte invisible pour la détection, archive ~2x plus légère
                    z.writestr(arc, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
                else:
                    z.write(f, arc)
    print(f"{OUT}  ({OUT.stat().st_size / 1024**2:.0f} Mo)")
