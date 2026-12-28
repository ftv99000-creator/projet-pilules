"""Stabilité du résultat : réentraîne le MLP avec 20 graines aléatoires (sur tout features.csv)
et mesure chaque fois la classification sur images/test. Donne une moyenne et un écart-type
au lieu d'un seul chiffre, qui peut dépendre de la graine et de la petite taille du test.
Usage : python tools/stability.py   (après tools/import_shape_medicine.py)"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import shapes  # noqa: E402
from src.counter import process_image  # noqa: E402

warnings.filterwarnings("ignore")
F = shapes.FEATURES
train = pd.read_csv("features.csv")
gt = pd.read_csv("ground_truth_objects.csv")

# mesures des objets détectés sur les images de test, associés à la boîte étiquetée qui les contient
lignes = []
for img, boxes in gt.groupby("image"):
    df, _, _ = process_image(Path("images/test") / img, None, method="auto")
    for _, o in df.iterrows():
        hit = boxes[(boxes.x1 <= o.cx) & (o.cx <= boxes.x2) & (boxes.y1 <= o.cy) & (o.cy <= boxes.y2)]
        if len(hit):
            lignes.append({**{k: o[k] for k in F}, "reel": hit.iloc[0].label, "regles": o["label"]})
test = pd.DataFrame(lignes)
Xte, yte = test[F].to_numpy(float), test["reel"].to_numpy()
print(f"{len(train)} objets d'entraînement, {len(test)} objets de test")
print(f"Règles de référence : {100 * (test['regles'] == test['reel']).mean():.1f} %")

scores = []
for seed in range(20):
    m = make_pipeline(StandardScaler(), MLPClassifier((8,), alpha=1e-3, max_iter=2000, random_state=seed))
    m.fit(train[F].to_numpy(float), train["label"].astype(str).to_numpy())
    scores.append(100 * (m.predict(Xte) == yte).mean())
s = np.array(scores)
print(f"MLP, 20 graines : moyenne {s.mean():.1f} %, écart-type {s.std():.1f}, min {s.min():.1f} %, max {s.max():.1f} %")
print("Scores :", " ".join(f"{v:.0f}" for v in s))