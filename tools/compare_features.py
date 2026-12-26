"""Compare plusieurs jeux de mesures et plusieurs modèles par validation croisée
PAR PHOTO SOURCE (les copies d'une même photo restent du même côté).
Usage : python tools/compare_features.py"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
df = pd.read_csv("features.csv")
df["source"] = df["image"].str.split(".rf.").str[0]
# dimensions du rectangle minimal, en pixels (dépendent de la distance de prise de vue)
df["long_side"] = np.sqrt(df["area"] / df["extent"] * df["aspect"])
df["short_side"] = np.sqrt(df["area"] / df["extent"] / df["aspect"])
y = df["label"].astype(str).to_numpy()
groups = df["source"].to_numpy()
classes = ["ronde", "ovale", "capsule"]

ensembles = {
    "actuel (aspect, circularité, remplissage)": ["aspect", "circularity", "extent"],
    "aspect + bouts (end10, end25)": ["aspect", "end10", "end25"],
    "aspect + remplissage + bouts": ["aspect", "extent", "end10", "end25"],
    "actuel + bouts": ["aspect", "circularity", "extent", "end10", "end25"],
    "actuel + aire": ["aspect", "circularity", "extent", "area"],
}
modeles = {
    "MLP 8": lambda: MLPClassifier((8,), alpha=1e-3, max_iter=2000, random_state=42),
    "MLP 16": lambda: MLPClassifier((16,), alpha=1e-3, max_iter=2000, random_state=42),
    "MLP 16-8": lambda: MLPClassifier((16, 8), alpha=1e-3, max_iter=2000, random_state=42),
    "Régression logistique": lambda: LogisticRegression(max_iter=2000),
}

resultats, preds = [], {}
for en, cols in ensembles.items():
    X = df[cols].to_numpy(dtype=float)
    for mn, mk in modeles.items():
        p = cross_val_predict(make_pipeline(StandardScaler(), mk()), X, y,
                              cv=GroupKFold(n_splits=5), groups=groups)
        preds[(en, mn)] = p
        resultats.append({"mesures": en, "modèle": mn,
                          "précision %": round(100 * (p == y).mean(), 1),
                          "précision équilibrée %": round(100 * balanced_accuracy_score(y, p), 1)})
res = pd.DataFrame(resultats).sort_values("précision équilibrée %", ascending=False)
print(f"{len(df)} objets, {df.source.nunique()} photos sources\n")
print(res.to_string(index=False))
best = res.iloc[0]
cm = confusion_matrix(y, preds[(best["mesures"], best["modèle"])], labels=classes)
print(f"\nMeilleur : {best['mesures']} + {best['modèle']}\nMatrice de confusion (lignes = réel) :")
print(pd.DataFrame(cm, index=classes, columns=classes).to_string())