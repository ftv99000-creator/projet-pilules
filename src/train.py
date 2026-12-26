"""Construit features.csv depuis images/train/<forme>/*.jpg|png puis entraîne le MLP.
Usage : python -m src.train"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import classifier, segmentation, shapes


def build_features(train_dir="images/train", method="saturation", background="white"):
    rows = []
    for cls in shapes.CLASSES:
        for p in sorted(Path(train_dir, cls).glob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            mask, _ = segmentation.segment(segmentation.load_image(p), method, background)
            for c in shapes.find_objects(mask):
                rows.append({**shapes.measure(c), "label": cls, "image": p.name})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    if "--features" in sys.argv:   # ex. features.csv produit par tools/import_shape_medicine.py
        df = pd.read_csv("features.csv")
    else:
        df = build_features()
        df.to_csv("features.csv", index=False)
    print(df["label"].value_counts().to_string())
    model, s_tr, s_va, _ = classifier.train(df)
    print(f"Précision entraînement : {s_tr:.3f} | validation : {s_va:.3f}")
    model = classifier.fit_all(df)                        # modèle final : toutes les données
    classifier.save(model)
    plt.plot(model[-1].estimators_[0].loss_curve_)
    plt.xlabel("itération"); plt.ylabel("perte"); plt.title("Courbe d'apprentissage")
    plt.savefig("results/courbe_perte.png", dpi=120)
    print("Modèle -> models/mlp.joblib ; courbe -> results/courbe_perte.png")
