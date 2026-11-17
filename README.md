# Reconnaissance automatique des plaques d'immatriculation tunisiennes (ALPR)

Projet de Vision par ordinateur, filière I3, FSS (2026-2027).

## Pipeline

```
image / vidéo
  -> 1. amélioration (débruitage, CLAHE, gamma)          [A]  src/enhancement
  -> 2. détection des véhicules (YOLO, COCO)              [A]  src/detection
  -> 3. détection de la plaque (YOLO fine-tuné Tunisie)   [A]  src/detection
  -> 4. redressement + prétraitement de la plaque         [B]  src/plate_preprocessing
  -> 5. OCR + règles syntaxiques tunisiennes              [B]  src/ocr
  -> texte : "123 تونس 4567"
```

Contrat entre A et B : `src/interfaces.py` (`detect_plates`, `read_plate`).

## Installation (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python scripts/check_env.py
```

Sans GPU NVIDIA, remplacer la 3e commande par `pip install torch==2.14.1 torchvision==0.29.1`.

> PC portable : brancher le chargeur et mettre Windows en mode « Performances optimales »
> avant d'entraîner ou de mesurer les FPS. Sur batterie, le GPU est bridé (environ 10 FPS au lieu de 80+).

## Structure

| Dossier | Contenu |
|---|---|
| `data/raw` | Datasets téléchargés (non versionnés) |
| `data/processed` | Données converties au format YOLO / OCR |
| `data/synthetic` | Plaques tunisiennes synthétiques |
| `models/weights` | Poids entraînés (non versionnés) |
| `src/` | Code source, un sous-dossier par étape |
| `notebooks/` | Exploration et expériences |
| `scripts/` | Scripts (téléchargement, entraînement, évaluation) |
| `app/` | Interface Streamlit |
| `results/` | Figures et métriques pour le rapport |
| `docs/` | Rapport, soutenance |

## Organisation Git

- `main` : version stable
- `detection` : branche de la personne A
- `ocr` : branche de la personne B
