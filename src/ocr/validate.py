"""Phase 7 : validation du format des matricules tunisiens (règles tirées des annotations réelles)."""
from __future__ import annotations

from dataclasses import replace  # copie d'un résultat avec un champ modifié

from src.interfaces import PlateReading  # structure de résultat commune


def is_valid_format(groups: list[str]) -> bool:
    """2 groupes de chiffres : série de 2-3 chiffres, puis numéro de 3-4 chiffres (98 % des plaques annotées)."""
    if len(groups) != 2:  # un seul groupe ou plus de deux : format invalide
        return False
    left, right = groups  # série (gauche) et numéro (droite)
    return 2 <= len(left) <= 3 and 3 <= len(right) <= 4  # longueurs observées dans le dataset


def validate(reading: PlateReading) -> PlateReading:
    """Renvoie la lecture avec is_valid_format renseigné."""
    return replace(reading, is_valid_format=is_valid_format(reading.extras["digits"]))