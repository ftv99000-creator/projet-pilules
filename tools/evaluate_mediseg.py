"""Évalue les méthodes figées sur la partition query de MEDISEG-Deploy."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.counter import process_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/external_mediseg_query"


def iou_matrix(pred, truth):
    """Compare des boîtes xywh dans les coordonnées de l'image."""
    a = np.asarray(pred, dtype=float).reshape(-1, 4).copy()
    b = np.asarray(truth, dtype=float).reshape(-1, 4).copy()
    a[:, 2:] += a[:, :2]
    b[:, 2:] += b[:, :2]
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(right - left, 0).prod(axis=2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1)


def match_boxes(iou, threshold=0.5):
    """Maximise d’abord le nombre de paires valides, puis leur IoU totale."""
    if not iou.size:
        return []
    valid = iou >= threshold
    bonus = min(iou.shape) + 1
    pi, ti = linear_sum_assignment(-(iou + bonus * valid))
    return [(int(p), int(t)) for p, t in zip(pi, ti) if valid[p, t]]


def evaluate(output, save_images=True):
    cv2.setNumThreads(1)
    data = json.loads((DATA / "query_annotations.coco.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in sorted(data["images"], key=lambda x: x["file_name"]):
        name = item["file_name"]
        truth = [a["bbox"] for a in data["annotations"] if a["image_id"] == item["id"]]
        path = DATA / "images" / name
        for method in ("multiseuil", "separation"):
            objects, counts, annotated = process_image(path, model=None, method=method)
            pred = objects[["x", "y", "width", "height"]].to_numpy() if len(objects) else []
            iou = iou_matrix(pred, truth)
            pairs = match_boxes(iou)
            tp = len(pairs)
            rows.append(dict(image=name, methode=method, reel=len(truth), compte=counts["total"],
                             erreur=abs(counts["total"] - len(truth)), VP=tp,
                             FP=len(pred) - tp, FN=len(truth) - tp))
            if save_images:
                matched = {p for p, _ in pairs}
                matched_truth = {t for _, t in pairs}
                image = cv2.imread(str(path))
                for i, (x, y, w, h) in enumerate(truth):
                    if i not in matched_truth:
                        cv2.rectangle(image, (round(x), round(y)), (round(x+w), round(y+h)),
                                      (0, 0, 255), 3)
                for i, (x, y, w, h) in enumerate(pred):
                    color = (0, 180, 0) if i in matched else (0, 150, 255)
                    cv2.rectangle(image, (int(x), int(y)), (int(x+w), int(y+h)), color, 2)
                dest = output / method
                dest.mkdir(exist_ok=True)
                cv2.imwrite(str(dest / name), image)
    detail = pd.DataFrame(rows)
    summary = detail.groupby("methode").agg(
        photos=("image", "count"), MAE=("erreur", "mean"),
        exact_pct=("erreur", lambda s: 100 * (s == 0).mean()),
        VP=("VP", "sum"), FP=("FP", "sum"), FN=("FN", "sum"))
    summary["precision"] = summary.VP / (summary.VP + summary.FP).replace(0, np.nan)
    summary["rappel"] = summary.VP / (summary.VP + summary.FN).replace(0, np.nan)
    summary["F1"] = 2 * summary.VP / (2 * summary.VP + summary.FP + summary.FN).replace(0, np.nan)
    detail.to_csv(output / "detail.csv", index=False)
    summary.to_csv(output / "resume.csv")
    return detail, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/mediseg_query")
    parser.add_argument("--sans-images", action="store_true")
    args = parser.parse_args()
    detail, summary = evaluate(args.output, not args.sans_images)
    print(detail.to_string(index=False))
    print(summary.to_string())
