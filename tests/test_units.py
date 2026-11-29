"""Tests unitaires : chaque module du pipeline, sans modèles lourds (faux détecteurs et faux OCR)."""
import types  # faux objets

import cv2  # dessin, flou, mesure
import numpy as np  # images synthétiques
import pytest  # framework de test

import src.ocr.best as best  # lecture avec secours (phase 7)
import src.pipeline.alpr as alpr  # pipeline complet
from src.enhancement.quality import check_plate_quality  # contrôle de qualité
from src.enhancement.sharpen import sharpen_plate  # netteté (phase 5)
from src.interfaces import PlateReading  # résultat de lecture
from src.ocr.validate import is_valid_format, validate  # règles de format (phase 7)
from src.plate_preprocessing.rectify import OUT_H, rectify  # redressement (phase 4)


def bright_plate():
    img = np.full((40, 120, 3), 210, np.uint8)  # fond clair
    cv2.putText(img, "179 911", (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)  # chiffres sombres
    return img


def reading(groups, conf, valid=False, attempt=None):
    extras = {"digits": groups} if attempt is None else {"digits": groups, "attempt": attempt}
    return PlateReading(" ".join(groups), conf, valid, " ".join(groups), extras)


# ---------- validation du format (phase 7) ----------
@pytest.mark.parametrize("groups, expected", [
    (["179", "911"], True),       # 3 + 3 chiffres
    (["123", "4567"], True),      # format le plus courant : 3 + 4
    (["95", "4245"], True),       # série de 2 chiffres
    (["1168", "67149"], False),   # chiffres en trop (erreur réelle du modèle)
    (["135604"], False),          # groupes fusionnés (erreur réelle du modèle)
    (["185", "80"], False),       # numéro trop court
    ([], False),                  # rien lu
])
def test_is_valid_format(groups, expected):
    assert is_valid_format(groups) is expected


def test_validate_sets_flag_without_mutating_input():
    r = reading(["179", "911"], 0.9)
    assert validate(r).is_valid_format is True and r.is_valid_format is False  # copie validée, original intact


# ---------- contrôle de qualité (phase 1 conditionnelle) ----------
def test_quality_sharp_plate_is_ok():
    q = check_plate_quality(bright_plate())
    assert q.ok and q.reasons == []


def test_quality_blurry_plate_is_flagged():
    q = check_plate_quality(cv2.GaussianBlur(bright_plate(), (0, 0), 4))
    assert not q.ok and "flou" in q.reasons


def test_quality_dark_plate_is_flagged():
    q = check_plate_quality((bright_plate() * 0.25).astype(np.uint8))
    assert not q.ok and "sombre" in q.reasons


# ---------- netteté (phase 5) ----------
def sharpness(img):
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def blurry_plate():
    img = np.full((110, 330, 3), 200, np.uint8)
    cv2.putText(img, "179 911", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 4)
    return cv2.GaussianBlur(img, (0, 0), 2.5)


def test_sharpen_leaves_sharp_plate_untouched():
    img = blurry_plate()
    assert sharpen_plate(img, blurry=False) is img  # renvoyée telle quelle


def test_sharpen_improves_blurry_plate_and_keeps_shape():
    img = blurry_plate()
    out = sharpen_plate(img, blurry=True)
    assert out.shape == img.shape and sharpness(out) > sharpness(img)


# ---------- redressement (phase 4) ----------
def test_rectify_returns_standard_height_and_aligned_variants():
    crop = np.full((50, 200, 3), 200, np.uint8)
    cv2.putText(crop, "179 911", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
    rr = rectify(crop)
    assert rr.method in ("coins", "rotation", "aucun") and rr.warped.shape[0] == OUT_H
    assert rr.gray.shape[:2] == rr.warped.shape[:2] == rr.binary.shape[:2]


# ---------- lecture avec secours (phase 7) ----------
def run_best(monkeypatch, seq):
    calls, it = [], iter(seq)

    def fake(*a, **k):
        calls.append(1)  # compte les appels de l'OCR
        return next(it)

    monkeypatch.setattr(best, "read_plate_custom", fake)  # OCR fine-tuné simulé
    monkeypatch.setattr(best, "read_plate", fake)  # OCR d'origine simulé
    return best.read_best(np.zeros((110, 330, 3), np.uint8)), len(calls)


def test_best_first_valid_reading_stops_early(monkeypatch):
    r, n = run_best(monkeypatch, [reading(["179", "911"], 0.9)])
    assert r.text == "179 911" and r.is_valid_format and n == 1


def test_best_fallback_uses_second_attempt(monkeypatch):
    r, n = run_best(monkeypatch, [reading(["1168", "67149"], 0.9), reading(["188", "6748"], 0.7)])
    assert r.text == "188 6748" and r.extras["attempt"] == 2 and n == 2


def test_best_no_valid_reading_returns_most_confident_marked_invalid(monkeypatch):
    r, n = run_best(monkeypatch, [reading(["1168", "67149"], 0.5), reading(["135604"], 0.8), reading(["18", "80"], 0.6)])
    assert not r.is_valid_format and r.text == "135604" and n == 3


# ---------- pipeline complet avec faux modules ----------
class Vehicle:
    cls, confidence = 2, 0.95


class FakePlate:
    box, confidence, vehicle = (10, 20, 90, 50), 0.82, Vehicle()

    def crop(self, img, pad=0.15):
        return bright_plate()


class FakeResult:
    def __init__(self, plates):
        self.plates, self.image = plates, np.zeros((100, 100, 3), np.uint8)


class FakeDetector:
    def __init__(self, seq):
        self.seq, self.calls = iter(seq), 0

    def detect(self, img):
        self.calls += 1
        return next(self.seq)


class FakeEnhancer:
    calls = 0

    def __call__(self, img, mode):
        self.calls += 1
        return types.SimpleNamespace(image=img)


IMG = np.zeros((100, 100, 3), np.uint8)


def make_alpr(seq, monkeypatch, conf=0.9, valid=True):
    monkeypatch.setattr(alpr, "rectify", lambda c: types.SimpleNamespace(warped=c))  # redressement simulé
    reader = lambda w: reading(["179", "911"], conf, valid, attempt=1)  # OCR simulé
    return alpr.ALPR(FakeDetector(seq), FakeEnhancer(), reader)


def test_alpr_good_plate_read_without_enhancement(monkeypatch):
    a = make_alpr([FakeResult([FakePlate()])], monkeypatch)
    r = a.run(IMG, debug=True)
    assert len(r) == 1 and r[0].text == "179 911" and not r[0].enhanced and a.enhancer.calls == 0
    assert set(r[0].debug) == {"crop", "rectified"}  # mode debug : images intermédiaires


def test_alpr_no_plate_triggers_enhancement_then_second_detection(monkeypatch):
    a = make_alpr([FakeResult([]), FakeResult([FakePlate()])], monkeypatch)
    assert len(a.run(IMG)) == 1 and a.detector.calls == 2 and a.enhancer.calls == 1  # filet de sécurité


def test_alpr_no_plate_anywhere_returns_empty_list(monkeypatch):
    assert make_alpr([FakeResult([]), FakeResult([])], monkeypatch).run(IMG) == []

@pytest.mark.parametrize("empty", [np.zeros((0, 40, 3), np.uint8), np.zeros((5, 40, 3), np.uint8)])
def test_alpr_skips_empty_or_tiny_plate_crop(monkeypatch, empty):
    class EmptyPlate(FakePlate):
        def crop(self, img, pad=0.15):
            return empty  # découpe vide ou minuscule (cas réel observé à 30 % de résolution)
    assert make_alpr([FakeResult([EmptyPlate()])], monkeypatch).run(IMG) == []  # ignorée, sans erreur
    
@pytest.mark.parametrize("delta, valid, expected", [(0.1, True, True), (-0.1, True, False), (0.1, False, False)])
def test_alpr_reliability_needs_valid_format_and_confidence(monkeypatch, delta, valid, expected):
    conf = alpr.CONF_MIN + delta  # relatif au seuil réglé dans alpr.py : le test reste juste si on change CONF_MIN
    assert make_alpr([FakeResult([FakePlate()])], monkeypatch, conf, valid).run(IMG)[0].reliable is expected

# ---------- catégorie de la plaque (mot arabe) ----------
from src.ocr.category import match_category, read_category  # noqa: E402


@pytest.mark.parametrize("text, expected", [
    ("تونس", "تونس"),             # lecture exacte
    ("تونىت", "تونس"),            # erreur réelle d'EasyOCR sur « تونس »
    ("تونىن", "تونس"),            # autre erreur réelle
    ("ن.ت", "ن.ت"),               # abréviation avec points
    ("الحرس الوطني", "الحرس الوطني"),
    ("xyz", None),                # rien ne ressemble : on ne devine pas
    ("", None),                   # rien lu
])
def test_match_category(text, expected):
    m = match_category(text)
    assert (m[0] if m else None) == expected


def test_read_category_ignores_digit_fragments():
    box = lambda x: [[x, 0], [x + 50, 0], [x + 50, 40], [x + 0, 40]]
    fake = types.SimpleNamespace(readtext=lambda img, detail=1, width_ths=0.1: [
        (box(10), "179", 0.9), (box(100), "تونىت", 0.6), (box(200), "911", 0.8)])
    assert read_category(np.zeros((110, 330, 3), np.uint8), fake)[0] == "تونس"  # seul le morceau arabe est utilisé



def test_read_category_handles_digits_merged_with_the_word():
    box = lambda x: [[x, 0], [x + 50, 0], [x + 50, 40], [x + 0, 40]]
    fake = types.SimpleNamespace(readtext=lambda img, detail=1, width_ths=0.1: [
        (box(10), "180 تونس", 0.8), (box(200), "3049", 0.9)])  # chiffres collés au mot dans le même morceau
    assert read_category(np.zeros((110, 330, 3), np.uint8), fake)[0] == "تونس"



def test_read_category_tries_inverted_variant_when_first_read_fails():
    box = lambda x: [[x, 0], [x + 50, 0], [x + 50, 40], [x + 0, 40]]
    def fake_read(img, detail=1, width_ths=0.1):
        word = "تونس" if img.mean() > 128 else "لن"  # plaque sombre : lecture ratée ; image inversée (claire) : lecture juste
        return [(box(100), word, 0.7)]
    dark_plate = np.full((110, 330, 3), 20, np.uint8)  # blanc sur noir : la variante inversée est claire
    fake = types.SimpleNamespace(readtext=fake_read)
    assert read_category(dark_plate, fake)[0] == "تونس"
    assert read_category(dark_plate, fake, n_variants=1) is None  # sans variantes : rien trouvé