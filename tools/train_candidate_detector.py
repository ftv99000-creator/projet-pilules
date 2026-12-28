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


def cross_validate(items):
    X, y, groups = training_arrays(items)
    rows = []
    by_name = {item[0]: item for item in items}
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        name = groups[test[0]]
        _, contours, features, truth, _, w, h, _ = by_name[name]
        for kind in ("logistique", "foret"):
            model = make_model(kind).fit(X[train], y[train])
            probability = model.predict_proba(features)[:, 1]
            for threshold in (0.6, 0.75, 0.85, 0.93, 0.97):
                for overlap in (0.15, 0.25, 0.35):
                    selected = candidate_detection.suppress(contours, probability, threshold, overlap)
                    rows.append(dict(image=name, modele=kind, seuil=threshold, recouvrement=overlap,
                                     **metrics(selected, truth, w, h)))
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["modele", "seuil", "recouvrement"]).agg(
        MAE=("erreur", "mean"), exact_pct=("erreur", lambda e: 100 * (e == 0).mean()),
        VP=("vrais_positifs", "sum"), FP=("faux_positifs", "sum"),
        FN=("faux_negatifs", "sum"),
    )
    summary["F1"] = 2 * summary.VP / (2 * summary.VP + summary.FP + summary.FN)
    return detail, summary.sort_values(["MAE", "F1"], ascending=[True, False])


def validate_hybrid(items):
    X, y, groups = training_arrays(items)
    by_name = {item[0]: item for item in items}
    rows = []
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        name = groups[test[0]]
        _, contours, features, truth, _, w, h, base = by_name[name]
        model = make_model("foret").fit(X[train], y[train])
        probability = model.predict_proba(features)[:, 1]
        rows.append(dict(image=name, methode="multiseuil", **metrics(base, truth, w, h)))
        for margin in (0.0, 0.1, 0.2):
            selected = candidate_detection.refine(base, contours, probability, margin)
            rows.append(dict(image=name, methode=f"ajustement_{margin:g}",
                             **metrics(selected, truth, w, h)))
        for threshold in (0.65, 0.8, 0.9, 0.97):
            for relative in (0.4, 0.6):
                selected = candidate_detection.augment(base, contours, probability, threshold, relative)
                label = f"hybride_{threshold:g}_{relative:g}"
                rows.append(dict(image=name, methode=label, **metrics(selected, truth, w, h)))
            selected = candidate_detection.split_merged(base, contours, probability, threshold)
            rows.append(dict(image=name, methode=f"separation_{threshold:g}",
                             **metrics(selected, truth, w, h)))
    detail = pd.DataFrame(rows)
    summary = detail.groupby("methode").agg(
        MAE=("erreur", "mean"), exact_pct=("erreur", lambda e: 100 * (e == 0).mean()),
        VP=("vrais_positifs", "sum"), FP=("faux_positifs", "sum"), FN=("faux_negatifs", "sum"),
    )
    summary["F1"] = 2 * summary.VP / (2 * summary.VP + summary.FP + summary.FN)
    return detail, summary.sort_values(["MAE", "F1"], ascending=[True, False])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", choices=["logistique", "foret"])
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--overlap", type=float, default=0.45)
    parser.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    items = load_validation()
    out = Path("results/candidate_detection")
    out.mkdir(parents=True, exist_ok=True)
    if args.save:
        X, y, _ = training_arrays(items)
        model = make_model(args.save).fit(X, y)
        Path("models").mkdir(exist_ok=True)
        joblib.dump(dict(model=model, threshold=args.threshold, overlap=args.overlap),
                    "models/contours_candidate.joblib")
        print("Modèle enregistré dans models/contours_candidate.joblib")
    elif args.hybrid:
        detail, summary = validate_hybrid(items)
        detail.to_csv(out / "hybride_par_photo.csv", index=False)
        summary.to_csv(out / "hybride_resume.csv")
        print(summary.to_string())
    else:
        detail, summary = cross_validate(items)
        detail.to_csv(out / "validation_par_photo.csv", index=False)
        summary.to_csv(out / "validation_resume.csv")
        print(summary.head(12).to_string())
