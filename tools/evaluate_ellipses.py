"""Compare les compléments par ellipses sur les partitions des photos réelles."""
import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import edge_detection, ellipse_detection, segmentation  # noqa: E402

DATA = Path("photos_reelles/images/reel_multi")


def evaluate(split, thresholds):
    truth = pd.read_csv(DATA / "ground_truth.csv")
    parity = 1 if split == "validation" else 0
    truth = truth[truth.image.map(lambda n: int(Path(n).stem.split("_")[-1]) % 2 == parity)]
    rows = []
    for _, row in truth.iterrows():
        image = segmentation.load_image(DATA / row.image)
        base = edge_detection.detect(image)
        extra = ellipse_detection.proposals(image)
        counts = {"multiseuil": len(base)}
        for threshold in thresholds:
            counts[f"ellipses_{threshold:g}"] = len(
                ellipse_detection.combine(base, extra, threshold))
        for method, count in counts.items():
            rows.append(dict(image=row.image, reel=row.total, methode=method,
                             compte=count, erreur=abs(count - row.total)))
        print(f"{split} {row.image} terminé", flush=True)
    detail = pd.DataFrame(rows)
    summary = detail.groupby("methode").agg(
        photos=("image", "count"), MAE=("erreur", "mean"),
        exact_pct=("erreur", lambda e: 100 * (e == 0).mean()),
    ).sort_values(["MAE", "exact_pct"], ascending=[True, False])
    return detail, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    if args.split == "test" and args.threshold is None:
        parser.error("Indiquer le seuil choisi sur la validation pour le test.")
    thresholds = [args.threshold] if args.threshold is not None else [0.8, 0.85, 0.9]
    cv2.setNumThreads(1)
    detail, summary = evaluate(args.split, thresholds)
    out = Path("results/ellipse_detection")
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / f"detail_{args.split}.csv", index=False)
    summary.to_csv(out / f"resume_{args.split}.csv")
    print(summary.to_string())
