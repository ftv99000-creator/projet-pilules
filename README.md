# Détection, comptage et classification de pilules (bonbons)

Détection classique (seuillage, morphologie, contours) + classification par MLP (scikit-learn).

## Installation
    pip install -r requirements.txt

## Utilisation (depuis la racine du projet)
    python -m src.train                      # features.csv + models/mlp.joblib
    python -m src.counter images/test/candies_03.jpg   # compte + classe 1 image (étapes dans results/)
    python -m src.counter photo.jpg --model none       # classification par règles
    python -m src.evaluate                   # MAE, comptage exact, MLP vs règles

## Données
- `images/train/{ronde,ovale,capsule}/` : photos d'entraînement, UNE forme par photo.
- `images/test/` + `ground_truth.csv` : photos d'évaluation (formes mélangées).
- ATTENTION : les images actuelles sont SYNTHÉTIQUES (`tools/make_synthetic.py`),
  juste pour tester le code. Remplacez-les par vos vraies photos.
  Fond noir : option `--background black`.

## Structure
    src/segmentation.py  prétraitement, 4 seuillages, morphologie
    src/shapes.py        contours, mesures, règles de référence
    src/classifier.py    MLP (StandardScaler + MLPClassifier)
    src/counter.py       pipeline complet + image annotée
    src/train.py         construction de features.csv + entraînement
    src/evaluate.py      évaluation et comparaison MLP / règles

## Utiliser le jeu Shape_Medicine (vraies pilules, CC BY 4.0)
Source : https://universe.roboflow.com/national-chung-cheng-university-miweg/shape_medicine
1. Télécharger l'export (compte Roboflow gratuit) au format YOLOv8, le dézipper dans `data/shape_medicine/`.
2. `python tools/import_shape_medicine.py`   (écrase features.csv, images/test, ground_truth.csv)
3. `python -m src.train --features`          (entraîne le MLP sur features.csv)
4. `python -m src.evaluate`                  (métriques + vraie matrice de confusion)
Correspondance des classes (modifiable dans le script) : tablet -> ronde, oval tablet -> ovale,
capsule -> capsule ; triangle, polygon, square tablet sont ignorées.
À citer dans le rapport : National Chung Cheng University, Shape_Medicine, Roboflow Universe, 2024.
