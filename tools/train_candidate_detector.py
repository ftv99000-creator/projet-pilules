"""Validation par photo d'un sélecteur de contours classique."""
import argparse
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import candidate_detection, edge_detection, segmentation  # noqa: E402
from tools.evaluate_candidate_recall import ANNOTATIONS, DATA, bounding_boxes, iou_matrix


def make_model(kind):
    if kind == "foret":
        return RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=4,
                                      class_weight="balanced", random_state=42, n_jobs=1)
    return make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced", max_iter=2000, random_state=42))


def load_validation():
    annotations = pd.read_csv(ANNOTATIONS)
    items = []
    for name, boxes in annotations.groupby("image"):
        image = segmentation.load_image(DATA / name)
        h, w = image.shape[:2]
        contours, features = candidate_detection.extract(image)
        truth = boxes[["x1", "y1", "x2", "y2"]].to_numpy()
        iou = iou_matrix(bounding_boxes(contours, w, h), truth)
        base = edge_detection.detect(image)
        items.append((name, contours, features, truth, iou, w, h, base))
    return items


def training_arrays(items):
    X, y, groups = [], [], []
    for name, _, features, _, iou, _, _, _ in items:
        best = iou.max(axis=1) if len(iou) else np.array([])
        usable = (best >= 0.5) | (best < 0.3)
        X.extend(features[usable])
        y.extend((best[usable] >= 0.5).astype(int))
        groups.extend([name] * int(usable.sum()))
    return np.asarray(X), np.asarray(y), np.asarray(groups)


def metrics(contours, truth, w, h):
    iou = iou_matrix(bounding_boxes(contours, w, h), truth)
    if len(contours):
        rows, cols = linear_sum_assignment(-iou)
        matched = int((iou[rows, cols] >= 0.5).sum())
    else:
        matched = 0
    return dict(reel=len(truth), compte=len(contours), erreur=abs(len(contours) - len(truth)),
                vrais_positifs=matched, faux_positifs=len(contours) - matched,
                faux_negatifs=len(truth) - matched)


def validate_separation(items, threshold):
    X, y, groups = training_arrays(items)
    by_name = {item[0]: item for item in items}
    rows = []
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        name = groups[test[0]]
        _, contours, features, truth, _, w, h, base = by_name[name]
        model = make_model("foret").fit(X[train], y[train])
        probability = model.predict_proba(features)[:, 1] if len(features) else []
        selected = candidate_detection.split_merged(base, contours, probability, threshold)
        for method, result in (("multiseuil", base), ("separation", selected)):
            rows.append(dict(image=name, methode=method, **metrics(result, truth, w, h)))
    detail = pd.DataFrame(rows)
    summary = detail.groupby("methode").agg(
        MAE=("erreur", "mean"), exact_pct=("erreur", lambda e: 100 * (e == 0).mean()),
        VP=("vrais_positifs", "sum"), FP=("faux_positifs", "sum"), FN=("faux_negatifs", "sum"),
    )
    summary["F1"] = 2 * summary.VP / (2 * summary.VP + summary.FP + summary.FN)
    return detail, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", choices=["logistique", "foret"])
    parser.add_argument("--threshold", type=float, default=0.65)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    items = load_validation()
    out = Path("results/candidate_detection")
    out.mkdir(parents=True, exist_ok=True)
    if args.save:
        X, y, _ = training_arrays(items)
        model = make_model(args.save).fit(X, y)
        Path("models").mkdir(exist_ok=True)
        joblib.dump(dict(model=model, threshold=args.threshold),
                    "models/contours_candidate.joblib")
        print("Modèle enregistré dans models/contours_candidate.joblib")
    else:
        detail, summary = validate_separation(items, args.threshold)
        detail.to_csv(out / "separation_validation_par_photo.csv", index=False)
        summary.to_csv(out / "separation_validation_resume.csv")
        print(summary.to_string())
