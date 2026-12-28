"""Évalue la séparation figée sur les boîtes de test annotées manuellement."""
import argparse
import sys
from pathlib import Path

import cv2
import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import candidate_detection, edge_detection, segmentation  # noqa: E402
from tools.evaluate_candidate_recall import DATA  # noqa: E402
from tools.train_candidate_detector import (load_validation, make_model, metrics,
                                             training_arrays)  # noqa: E402

THRESHOLD = 0.65


def train():
    X, y, _ = training_arrays(load_validation())
    return make_model("foret").fit(X, y)


def evaluate(model, threshold=THRESHOLD):
    annotations = pd.read_csv("data/annotations_test_400x300.csv")
    rows = []
    for name, boxes in annotations.groupby("image"):
        image = segmentation.load_image(DATA / name)
        h, w = image.shape[:2]
        truth = boxes[["x1", "y1", "x2", "y2"]].to_numpy()
        base = edge_detection.detect(image)
        contours, features = candidate_detection.extract(image)
        probabilities = model.predict_proba(features)[:, 1] if len(features) else []
        separated = candidate_detection.split_merged(base, contours, probabilities, threshold)
        for method, selected in (("multiseuil", base), ("separation", separated)):
            rows.append(dict(image=name, methode=method, **metrics(selected, truth, w, h)))
    detail = pd.DataFrame(rows)
    summary = detail.groupby("methode").agg(
        MAE=("erreur", "mean"), exact_pct=("erreur", lambda e: 100 * (e == 0).mean()),
        VP=("vrais_positifs", "sum"), FP=("faux_positifs", "sum"), FN=("faux_negatifs", "sum"),
    )
    summary["F1"] = 2 * summary.VP / (2 * summary.VP + summary.FP + summary.FN)
    return detail, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-model", action="store_true",
                        help="Réentraîner et remplacer le fichier indiqué par --model")
    parser.add_argument("--model", type=Path, default=Path("models/contours_separation.joblib"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.save_model:
        model = train()
        args.model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(model=model, threshold=THRESHOLD), args.model)
        print(f"Modèle enregistré dans {args.model}")
        sys.exit(0)
    settings = joblib.load(args.model)
    detail, summary = evaluate(settings["model"], settings["threshold"])
    out = Path("results/candidate_detection")
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / "separation_test_par_photo.csv", index=False)
    summary.to_csv(out / "separation_test_resume.csv")
    print(summary.to_string())
