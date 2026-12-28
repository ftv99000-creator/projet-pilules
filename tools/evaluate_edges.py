"""Compare les contours multiseuils à la référence sur une partition fixe."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import edge_detection, segmentation, shapes  # noqa: E402

DATA = Path("photos_reelles/images/reel_multi")


def evaluate(split):
    truth = pd.read_csv(DATA / "ground_truth.csv")
    parity = 1 if split == "validation" else 0
    truth = truth[truth.image.map(lambda n: int(Path(n).stem.split("_")[-1]) % 2 == parity)]
    rows = []
    for _, row in truth.iterrows():
        image = segmentation.load_image(DATA / row.image)
        h, w = image.shape[:2]
        mask, _ = segmentation.segment(image)
        baseline = shapes.find_objects(mask, 0.003 * h * w, True, 0.3)
        detected = edge_detection.detect(image)
        for name, contours in (("reference", baseline), ("multiseuil", detected)):
            rows.append(dict(image=row.image, reel=row.total, methode=name,
                             compte=len(contours), erreur=abs(len(contours) - row.total)))
    detail = pd.DataFrame(rows)
    summary = detail.groupby("methode").agg(
        photos=("image", "count"), MAE=("erreur", "mean"),
        exact_pct=("erreur", lambda e: 100 * (e == 0).mean()),
    )
    return detail, summary


def preview(split, destination):
    """Enregistre les contours avant et après, avec les comptes réels."""
    truth = pd.read_csv(DATA / "ground_truth.csv")
    parity = 1 if split == "validation" else 0
    truth = truth[truth.image.map(lambda n: int(Path(n).stem.split("_")[-1]) % 2 == parity)]
    tiles = []
    for _, row in truth.iterrows():
        image = segmentation.load_image(DATA / row.image)
        h, w = image.shape[:2]
        mask, _ = segmentation.segment(image)
        baseline = shapes.find_objects(mask, 0.003 * h * w, True, 0.3)
        panels = []
        for label, contours in (("Auto", baseline), ("Multiseuil", edge_detection.detect(image))):
            panel = np.full((200, 240, 3), 245, np.uint8)
            annotated = image.copy()
            cv2.drawContours(annotated, contours, -1, (0, 210, 0), 2)
            scale = min(240 / w, 172 / h)
            resized = cv2.resize(annotated, (round(w * scale), round(h * scale)))
            rh, rw = resized.shape[:2]
            x, y = (240 - rw) // 2, 28 + (172 - rh) // 2
            panel[y:y + rh, x:x + rw] = resized
            title = f"{row.image[5:7]} {label}: {len(contours)} / {row.total}"
            cv2.putText(panel, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (20, 20, 20), 1)
            panels.append(panel)
        tiles.append(np.hstack(panels))
    if not tiles:
        raise ValueError("Aucune photo dans ce groupe.")
    blank = np.full_like(tiles[0], 245)
    tiles.extend([blank] * ((-len(tiles)) % 3))
    cv2.imwrite(str(destination), np.vstack([np.hstack(tiles[i:i + 3])
                                           for i in range(0, len(tiles), 3)]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--preview", action="store_true", help="Exporter les contours comparés")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    detail, summary = evaluate(args.split)
    out = Path("results/edge_detection")
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / f"detail_{args.split}.csv", index=False)
    summary.to_csv(out / f"resume_{args.split}.csv")
    if args.preview:
        preview(args.split, out / f"apercu_{args.split}.jpg")
    print(summary.to_string())
