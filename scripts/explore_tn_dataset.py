"""Exploration du Tunisian Licensed Plates Dataset (format Pascal VOC).

Vérifie : nombre d'objets par image, tailles d'images, tailles/ratios des boîtes,
cohérence taille XML vs image réelle, orientation EXIF.
Sauvegarde des statistiques et une mosaïque d'exemples dans results/.

Usage : python scripts/explore_tn_dataset.py
"""
from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/kagglehub/datasets/achrafkhazri/labeled-licence-plates-dataset/versions/1/dataset"
OUT_FIG = ROOT / "results/figures"
OUT_MET = ROOT / "results/metrics"


def parse(xml_path: Path) -> dict:
    r = ET.parse(xml_path).getroot()
    w, h = int(r.find("size/width").text), int(r.find("size/height").text)
    boxes = []
    for o in r.findall("object"):
        b = o.find("bndbox")
        boxes.append((o.find("name").text, *(int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return {"xml_w": w, "xml_h": h, "boxes": boxes}


rows = []
for split in ("train", "test"):
    for xml in sorted((DATA / split).glob("*.xml")):
        img_path = xml.with_suffix(".jpg")
        ann = parse(xml)
        with Image.open(img_path) as im:
            real_w, real_h = im.size
            exif_orient = im.getexif().get(0x0112, 1)
        for name, x1, y1, x2, y2 in ann["boxes"]:
            rows.append(dict(split=split, file=img_path.name, cls=name,
                             xml_w=ann["xml_w"], xml_h=ann["xml_h"], real_w=real_w, real_h=real_h,
                             exif=exif_orient, x1=x1, y1=y1, x2=x2, y2=y2,
                             n_obj=len(ann["boxes"])))

df = pd.DataFrame(rows)
df["bw"], df["bh"] = df.x2 - df.x1, df.y2 - df.y1
df["ratio"] = df.bw / df.bh.clip(lower=1)
df["rel_area"] = df.bw * df.bh / (df.real_w * df.real_h)
df["size_mismatch"] = (df.xml_w != df.real_w) | (df.xml_h != df.real_h)
df["out_of_bounds"] = (df.x1 < 0) | (df.y1 < 0) | (df.x2 > df.real_w) | (df.y2 > df.real_h)
OUT_MET.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_MET / "tn_dataset_boxes.csv", index=False)

imgs = df.drop_duplicates(["split", "file"])
print("=== Images / objets ===")
print(imgs.groupby("split").size().rename("images").to_string())
print(df.groupby("split").size().rename("plaques").to_string())
print("classes :", df.cls.value_counts().to_dict())
print("plaques par image :", imgs.n_obj.value_counts().sort_index().to_dict())
print("\n=== Tailles d'images (réelles) ===")
print(imgs[["real_w", "real_h"]].describe().loc[["min", "50%", "max"]].to_string())
print("orientation EXIF :", imgs.exif.value_counts().to_dict(), "(1 = normale)")
print("taille XML != image réelle :", int(imgs.size_mismatch.sum()))
print("\n=== Boîtes ===")
print(df[["bw", "bh", "ratio", "rel_area"]].describe(percentiles=[.05, .5, .95]).round(3).to_string())
print("boîtes hors image :", int(df.out_of_bounds.sum()))
print("ratio < 1 (plus hautes que larges) :", int((df.ratio < 1).sum()))
print("ratio entre 1 et 2.5 (plaques carrées / 2 lignes ?) :", int(((df.ratio >= 1) & (df.ratio < 2.5)).sum()))
print("plaques < 20 px de haut :", int((df.bh < 20).sum()))

# Histogrammes
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(df.ratio, bins=50); ax[0].set_title("Ratio largeur / hauteur des plaques")
ax[1].hist(df.bh, bins=50); ax[1].set_title("Hauteur des plaques (px)")
ax[2].hist(df.rel_area * 100, bins=50); ax[2].set_title("Surface plaque / image (%)")
fig.tight_layout(); fig.savefig(OUT_FIG / "tn_dataset_stats.png", dpi=110); plt.close(fig)


def mosaic(sub: pd.DataFrame, path: Path, n: int = 16, title: str = "") -> None:
    sub = sub.sample(min(n, len(sub)), random_state=0) if len(sub) > n else sub
    cols = 4
    rows_ = max(1, -(-len(sub) // cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(16, 4 * rows_))
    for a in axes.ravel():
        a.axis("off")
    for a, (_, r) in zip(axes.ravel(), sub.iterrows()):
        im = cv2.imread(str(DATA / r.split / r.file))  # cv2 ignore l'EXIF ici ? voir IMREAD_*
        cv2.rectangle(im, (r.x1, r.y1), (r.x2, r.y2), (0, 255, 0), max(2, im.shape[1] // 200))
        a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        a.set_title(f"{r.split}/{r.file}  ratio={r.ratio:.2f}  exif={r.exif}", fontsize=9)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


random.seed(0)
mosaic(df, OUT_FIG / "tn_dataset_samples.png", title="Échantillon aléatoire")
mosaic(df[df.ratio < 2.5], OUT_FIG / "tn_dataset_suspects.png", title="Boîtes à ratio < 2.5 (suspectes ou plaques carrées)")
mosaic(df[df.exif != 1], OUT_FIG / "tn_dataset_exif.png", title="Images avec rotation EXIF")
print("\nFigures sauvegardées dans", OUT_FIG)
