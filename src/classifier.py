"""Étape 7 : classification par réseau de neurones non profond (MLP)."""
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .shapes import FEATURES

SEED = 42


def build_model(hidden=(8,), alpha=1e-3):
    """Normalisation + MLP (1 couche cachée de 8 neurones, ReLU, Adam, L2)."""
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                      alpha=alpha, max_iter=2000, random_state=SEED))


def train(df, hidden=(8,), alpha=1e-3):
    """Entraîne sur un DataFrame (colonnes FEATURES + 'label' [+ 'image']).
    Découpage ~80/20. Si 'image' existe, toutes les copies d'une même photo source
    (augmentations Roboflow : nom avant '.rf.') restent du MÊME côté : sinon la
    validation contiendrait des copies de pilules vues à l'entraînement.
    Retourne (modèle, score_train, score_val, split)."""
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["label"].astype(str).to_numpy()
    if "image" in df:
        groups = df["image"].astype(str).str.split(".rf.").str[0].to_numpy()
        for seed in range(SEED, SEED + 50):       # cherche un découpage où chaque forme est validée
            tr, va = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(X, y, groups))
            if all((y[va] == c).sum() >= 5 for c in set(y)):
                break
        Xtr, Xva, ytr, yva = X[tr], X[va], y[tr], y[va]
    else:
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    model = build_model(hidden, alpha).fit(Xtr, ytr)
    return model, model.score(Xtr, ytr), model.score(Xva, yva), (Xva, yva)


def save(model, path="models/mlp.joblib"):
    joblib.dump(model, path)


def load(path="models/mlp.joblib"):
    return joblib.load(path)


def predict(model, measures):
    """measures : liste de dict de mesures -> (labels, probabilités max)."""
    if not measures:
        return [], []
    X = np.array([[m[f] for f in FEATURES] for m in measures])
    proba = model.predict_proba(X)
    labels = model.classes_[proba.argmax(1)]
    return list(labels), list(proba.max(1))
