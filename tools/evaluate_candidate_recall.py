"""Mesure la couverture des propositions sur les boîtes de validation annotées."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import edge_detection, ellipse_detection, segmentation  # noqa: E402

DATA = Path("photos_reelles/images/reel_multi")
ANNOTATIONS = Path("data/annotations_validation_400x300.csv")


def bounding_boxes(contours, width, height):
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        boxes.append((x * 400 / width, y * 300 / height,
                      (x + w) * 400 / width, (y + h) * 300 / height))
    return np.asarray(boxes, dtype=float).reshape(-1, 4)


def iou_matrix(boxes, truth):
    left = np.maximum(boxes[:, None, :2], truth[None, :, :2])
    right = np.minimum(boxes[:, None, 2:], truth[None, :, 2:])
    intersection = np.maximum(right - left, 0).prod(axis=2)
    area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    true_area = np.maximum(truth[:, 2:] - truth[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area[:, None] + true_area[None, :] - intersection, 1)


def main():
    cv2.setNumThreads(1)
    annotations = pd.read_csv(ANNOTATIONS)
    rows = []
    for name, boxes in annotations.groupby("image"):
        image = segmentation.load_image(DATA / name)
        h, w = image.shape[:2]
        truth = boxes[["x1", "y1", "x2", "y2"]].to_numpy()
        raw = edge_detection.detect(image, return_candidates=True)
        ellipses = ellipse_detection.proposals(image)
        for method, proposals in (("contours", raw), ("ellipses", ellipses),
                                  ("ensemble", raw + ellipses)):
            bounds = bounding_boxes([c for _, c in proposals], w, h)
            iou = iou_matrix(bounds, truth)
            best = iou.max(axis=0) if len(iou) else np.zeros(len(truth))
            rows.append(dict(image=name, methode=method, objets=len(truth),
                             couverts_40=int((best >= 0.4).sum()),
                             couverts_50=int((best >= 0.5).sum()),
                             propositions=len(proposals)))
    detail = pd.DataFrame(rows)
    out = Path("results/ellipse_detection")
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / "couverture_validation.csv", index=False)
    print(detail.groupby("methode")[["objets", "couverts_40", "couverts_50",
                                    "propositions"]].sum().to_string())


if __name__ == "__main__":
    main()
