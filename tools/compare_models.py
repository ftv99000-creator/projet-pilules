"""Compare un MLP seul et un comité de MLP, avec plusieurs forces de régularisation (alpha).
Pour chaque configuration : précision en validation croisée par photo source (moyenne sur
2 graines) ET précision sur images/test (moyenne et écart-type sur 6 graines).
Usage : python tools/compare_models.py   (compter quelques minutes)"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import shapes  # noqa: E402
from src.counter import process_image  # noqa: E402

warnings.filterwarnings("ignore")
F = shapes.FEATURES
train = pd.read_csv("features.csv")
X = train[F].to_numpy(float)
y = train["label"].astype(str).to_numpy()
groups = train["image"].str.split(".rf.").str[0].to_numpy()

gt = pd.read_csv("ground_truth_objects.csv")
lignes = []
for img, boxes in gt.groupby("image"):
    df, _, _ = process_image(Path("images/test") / img, None, method="auto")
    for _, o in df.iterrows():
        hit = boxes[(boxes.x1 <= o.cx) & (o.cx <= boxes.x2) & (boxes.y1 <= o.cy) & (o.cy <= boxes.y2)]
        if len(hit):
            lignes.append({**{k: o[k] for k in F}, "reel": hit.iloc[0].label})
test = pd.DataFrame(lignes)
Xte, yte = test[F].to_numpy(float), test["reel"].to_numpy()


def fabrique(n_modeles, alpha, graine):
    def mlp(i):
        return MLPClassifier((8,), alpha=alpha, max_iter=2000, random_state=graine * 100 + i)
    if n_modeles == 1:
        return make_pipeline(StandardScaler(), mlp(0))
    return make_pipeline(StandardScaler(),
                         VotingClassifier([(f"m{i}", mlp(i)) for i in range(n_modeles)], voting="soft"))


configs = [("MLP seul, alpha 0,001", 1, 1e-3), ("MLP seul, alpha 0,1", 1, 0.1), ("MLP seul, alpha 1", 1, 1.0),
           ("Comité de 10, alpha 0,001", 10, 1e-3), ("Comité de 10, alpha 0,1", 10, 0.1),
           ("Comité de 10, alpha 1", 10, 1.0)]
print(f"{len(train)} objets d'entraînement, {len(test)} objets de test\n")
res = []
for nom, n, alpha in configs:
    cv = [100 * (cross_val_predict(fabrique(n, alpha, g), X, y, cv=GroupKFold(n_splits=5),
                                   groups=groups) == y).mean() for g in (1, 2)]
    te = [100 * (fabrique(n, alpha, g).fit(X, y).predict(Xte) == yte).mean() for g in range(6)]
    res.append({"configuration": nom, "validation croisée %": round(float(np.mean(cv)), 1),
                "test moyenne %": round(float(np.mean(te)), 1), "test écart-type": round(float(np.std(te)), 1),
                "test min %": round(min(te), 1), "test max %": round(max(te), 1)})
    print(res[-1], flush=True)
print()
print(pd.DataFrame(res).to_string(index=False))