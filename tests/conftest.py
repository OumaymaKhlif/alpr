import torch  # noqa: F401  # importé en premier (évite l'erreur DLL de Windows quand cv2 est chargé avant)
import sys  # chemin d'import
from pathlib import Path  # chemins portables

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # permet d'importer src/ depuis les tests