# Exigences de l'enseignante (à respecter dans tout le code)

## 1. Montrer toutes les étapes
Chaque étape du pipeline doit produire une sortie visualisable :

| # | Étape | Sortie à montrer |
|---|---|---|
| 0 | Image d'entrée | image brute |
| 1 | Amélioration | avant / après (débruitage, contraste, luminance) |
| 2 | Détection voiture | boîtes + classe + score |
| 3 | Détection plaque | boîte de la plaque dans chaque voiture |
| 4 | Redressement | 4 coins trouvés + plaque redressée |
| 5 | Prétraitement | niveaux de gris, contraste, binarisation |
| 6 | Netteté (contribution) | plaque avant / après |
| 7 | OCR | texte brut + confiance |
| 8 | Validation | texte corrigé au format tunisien |

Règle : toute fonction du pipeline accepte un mode `debug` qui renvoie ses images intermédiaires.

## 2. Contribution originale du groupe
- **Netteté** : amélioration de la netteté des plaques, mesurée avant / après sur l'OCR.
- **Architecture** : modification des modèles, gardée seulement si l'ablation montre un gain.

Règle : toute amélioration est comparée à une baseline avec des chiffres (mAP, CER, précision plaque, FPS).
