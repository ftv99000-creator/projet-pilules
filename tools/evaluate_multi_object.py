"""Évaluation du comptage sur des images synthétiques multi-objets."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classifier
from src.counter import process_image
from src.shapes import CLASSES


def evaluate_counting(model, test_dir, ground_truth, min_area=500):
    gt = pd.read_csv(ground_truth)
    rows = []
    for _, truth in gt.iterrows():
        _, counts, _ = process_image(
            Path(test_dir) / truth["image"],
            model,
            method="auto",
            min_area=min_area,
        )
        error = abs(counts["total"] - truth["total"])
        rows.append({
            "image": truth["image"],
            "level": truth["level"],
            "total_reel": truth["total"],
            "total_compte": counts["total"],
            "erreur_absolue": error,
        })
    detail = pd.DataFrame(rows)
    mae = detail["erreur_absolue"].mean()
    exact = 100 * (detail["erreur_absolue"] == 0).mean()
    return mae, exact, detail


def evaluate_objects(model, test_dir, ground_truth_objects, min_area=500):
    truth = pd.read_csv(ground_truth_objects)
    pairs = []
    unmatched = 0

    for image_name, truth_objects in truth.groupby("image"):
        detected, _, _ = process_image(
            Path(test_dir) / image_name,
            model,
            method="auto",
            min_area=min_area,
        )
        for _, point in truth_objects.iterrows():
            if len(detected) == 0:
                unmatched += 1
                continue
            distances = ((detected["cx"] - point["cx"]) ** 2
                         + (detected["cy"] - point["cy"]) ** 2) ** 0.5
            nearest = int(distances.idxmin())
            if distances.loc[nearest] <= 35:
                pairs.append((point["label"], detected.loc[nearest, "label"]))
                detected = detected.drop(index=nearest)
            else:
                unmatched += 1

    confusion = pd.crosstab(
        pd.DataFrame(pairs, columns=["reel", "predit"])["reel"],
        pd.DataFrame(pairs, columns=["reel", "predit"])["predit"],
    ).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    accuracy = 100 * sum(real == predicted for real, predicted in pairs) / len(pairs)
    return accuracy, unmatched, confusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", default="images/multi_object/test")
    parser.add_argument("--ground-truth", default="images/multi_object/ground_truth.csv")
    parser.add_argument("--ground-truth-objects",
                        default="images/multi_object/ground_truth_objects.csv")
    parser.add_argument("--model", default="models/mlp.joblib")
    parser.add_argument("--rules", action="store_true")
    parser.add_argument("--output", default="results/multi_object")
    parser.add_argument("--min-area", type=int, default=500)
    args = parser.parse_args()

    model = None if args.rules else classifier.load(args.model)
    mae, exact, detail = evaluate_counting(
        model, args.test_dir, args.ground_truth, args.min_area
    )
    accuracy, unmatched, confusion = evaluate_objects(
        model, args.test_dir, args.ground_truth_objects, args.min_area
    )

    print(f"MAE : {mae:.3f}")
    print(f"Comptage exact : {exact:.2f} %")
    print(f"Classification objets : {accuracy:.2f} %")
    print(f"Objets réels non appariés : {unmatched}")
    print("\nMatrice de confusion :")
    print(confusion)
    print("\nDétail par image :")
    print(detail.to_string(index=False))

    level_summary = (
        detail.groupby("level")
        .agg(
            MAE=("erreur_absolue", "mean"),
            comptage_exact_pct=("erreur_absolue", lambda values: 100 * (values == 0).mean()),
        )
        .reset_index()
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output / "detail.csv", index=False)
    level_summary.to_csv(output / "par_niveau.csv", index=False)
    confusion.to_csv(output / "confusion.csv")
    print(f"\nRésultats -> {output}")


if __name__ == "__main__":
    main()
