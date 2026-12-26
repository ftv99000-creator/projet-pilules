"""Montre les pilules mal classées (validation croisée par photo source) : analyse des échecs.
Écrit results/erreurs_ovale_capsule.png et affiche la liste.
Usage : python tools/show_errors.py   (après tools/import_shape_medicine.py)"""
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
FEATURES = ["aspect", "circularity", "extent"]
df = pd.read_csv("features.csv")
if "path" not in df:
    raise SystemExit("Relancez d'abord : python tools/import_shape_medicine.py")
df["source"] = df["image"].str.split(".rf.").str[0]
y = df["label"].astype(str).to_numpy()
model = make_pipeline(StandardScaler(), MLPClassifier((8,), alpha=1e-3, max_iter=2000, random_state=42))
df["predit"] = cross_val_predict(model, df[FEATURES].to_numpy(float), y,
                                 cv=GroupKFold(n_splits=5), groups=df["source"].to_numpy())
err = df[df["label"] != df["predit"]]
print(f"{len(err)} erreurs sur {len(df)} objets ({100 * len(err) / len(df):.1f} %)")
print(pd.crosstab(df["label"], df["predit"]).to_string(), "\n")


def vignette(r, hauteur=170):
    img = cv2.imread(r["path"])
    m = int(0.25 * max(r["bw"], r["bh"]))
    y0, y1 = max(r["by"] - m, 0), r["by"] + r["bh"] + m
    x0, x1 = max(r["bx"] - m, 0), r["bx"] + r["bw"] + m
    c = img[y0:y1, x0:x1]
    c = cv2.resize(c, (max(int(c.shape[1] * hauteur / c.shape[0]), 60), hauteur))
    bande = np.full((38, c.shape[1], 3), 255, np.uint8)
    cv2.putText(bande, f"reel {r['label']}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(bande, f"predit {r['predit']}", (3, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1)
    return np.vstack([c, bande])


lignes = []
for reel, pred in [("ovale", "capsule"), ("capsule", "ovale")]:
    sel = err[(err["label"] == reel) & (err["predit"] == pred)].head(7)
    print(f"{reel} pris pour {pred} :")
    print(sel[["image", "aspect", "circularity", "extent", "end10"]].round(2).to_string(index=False), "\n")
    if len(sel):
        vs = [vignette(r) for _, r in sel.iterrows()]
        h = max(v.shape[0] for v in vs)
        vs = [cv2.copyMakeBorder(v, 0, h - v.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for v in vs]
        lignes.append(np.hstack(vs))
if lignes:
    W = max(l.shape[1] for l in lignes)
    lignes = [cv2.copyMakeBorder(l, 0, 8, 0, W - l.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for l in lignes]
    Path("results").mkdir(exist_ok=True)
    ok, buf = cv2.imencode(".png", np.vstack(lignes))
    buf.tofile("results/erreurs_ovale_capsule.png")
    print("Image -> results/erreurs_ovale_capsule.png")