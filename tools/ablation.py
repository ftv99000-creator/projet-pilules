"""Étude d'ablation des principaux choix du pipeline."""
import argparse
import sys
import warnings
from pathlib import Path

import cv2
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classifier, segmentation, shapes  # noqa: E402
from src.counter import process_image  # noqa: E402


MAP = {"tablet": "ronde", "oval tablet": "ovale", "capsule": "capsule"}
IMG_EXT = {".jpg", ".jpeg", ".png"}


def find_dataset(data_dir):
    data_dir = Path(data_dir)
    yaml_path = data_dir / "data.yaml"
    if not yaml_path.exists():
        found = list(data_dir.rglob("data.yaml"))
        if not found:
            raise FileNotFoundError(f"data.yaml introuvable dans {data_dir}")
        yaml_path = found[0]
    return yaml_path.parent


def read_boxes(label_file, names, width, height):
    boxes = []
    for line in label_file.read_text().splitlines():
        values = line.split()
        if len(values) < 5:
            continue
        cls, cx, cy, w, h = values[:5]
        cx, cy, w, h = map(float, (cx, cy, w, h))
        boxes.append((names[int(cls)], int((cx - w / 2) * width),
                      int((cy - h / 2) * height),
                      int((cx + w / 2) * width),
                      int((cy + h / 2) * height)))
    return boxes


def contour_for_box(contours, box):
    _, x1, y1, x2, y2 = box
    best = None
    for contour in contours:
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            if best is None or cv2.contourArea(contour) > cv2.contourArea(best):
                best = contour
    return best


def build_raw_features(dataset, use_polarity, remove_shadows, use_convex_hull):
    data = yaml.safe_load((dataset / "data.yaml").read_text())
    names = data["names"]
    names = list(names.values()) if isinstance(names, dict) else names
    rows = []
    for split in ("train", "valid"):
        labels_dir = dataset / split / "labels"
        images_dir = dataset / split / "images"
        if not labels_dir.exists():
            continue
        for label_file in sorted(labels_dir.glob("*.txt")):
            image_path = next(
                (path for path in images_dir.glob(label_file.stem + ".*")
                 if path.suffix.lower() in IMG_EXT),
                None,
            )
            if image_path is None:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            height, width = image.shape[:2]
            mask, _ = segmentation.segment(
                image,
                use_polarity=use_polarity,
                remove_shadows=remove_shadows,
                use_convex_hull=use_convex_hull,
            )
            contours = shapes.find_objects(
                mask, 0.002 * height * width,
                reject_border=True, max_frac=0.3,
            )
            for name, x1, y1, x2, y2 in read_boxes(
                label_file, names, width, height
            ):
                if name not in MAP:
                    continue
                contour = contour_for_box(contours, (name, x1, y1, x2, y2))
                if contour is not None:
                    rows.append({
                        **shapes.measure(contour),
                        "label": MAP[name],
                        "image": image_path.name,
                    })
    return pd.DataFrame(rows)


def remove_copies(df):
    df = df.copy()
    df["source"] = df["image"].str.split(".rf.").str[0]
    df = df.sort_values(["source", "label", "area"]).reset_index(drop=True)
    copy = (
        df["source"].eq(df["source"].shift())
        & df["label"].eq(df["label"].shift())
        & ((df["area"] - df["area"].shift()).abs() / df["area"] < 0.03)
        & ((df["aspect"] - df["aspect"].shift()).abs() < 0.08)
    )
    return df.loc[~copy].drop(columns="source")


def evaluate_objects(model, test_dir, ground_truth_objects,
                     use_polarity=True, remove_shadows=True,
                     use_convex_hull=True):
    truth = pd.read_csv(ground_truth_objects)
    pairs = []
    for image_name, boxes in truth.groupby("image"):
        df, _, _ = process_image(
            Path(test_dir) / image_name,
            model,
            method="auto",
            use_polarity=use_polarity,
            remove_shadows=remove_shadows,
            use_convex_hull=use_convex_hull,
        )
        for _, obj in df.iterrows():
            hit = boxes[
                (boxes.x1 <= obj.cx)
                & (obj.cx <= boxes.x2)
                & (boxes.y1 <= obj.cy)
                & (obj.cy <= boxes.y2)
            ]
            if len(hit):
                pairs.append((hit.iloc[0].label, obj.label))
    return 100 * sum(real == predicted for real, predicted in pairs) / len(pairs)


def evaluate_counting(model, gt, test_dir,
                      use_polarity=True, remove_shadows=True,
                      use_convex_hull=True):
    rows = []
    for _, row in gt.iterrows():
        _, counts, _ = process_image(
            Path(test_dir) / row["image"],
            model,
            method="auto",
            use_polarity=use_polarity,
            remove_shadows=remove_shadows,
            use_convex_hull=use_convex_hull,
        )
        rows.append((abs(counts["total"] - row["total"]), counts["total"] == row["total"]))
    errors = [error for error, _ in rows]
    exact = [exact for _, exact in rows]
    return sum(errors) / len(errors), 100 * sum(exact) / len(exact)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/shape_medicine")
    parser.add_argument("--test-dir", default="images/test")
    parser.add_argument("--ground-truth", default="ground_truth.csv")
    parser.add_argument("--ground-truth-objects", default="ground_truth_objects.csv")
    parser.add_argument("--output", default="results/ablation.csv")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    dataset = find_dataset(args.src)
    gt = pd.read_csv(args.ground_truth)
    configurations = {
        "complet": (True, True, True, True),
        "sans polarite": (False, True, True, True),
        "sans suppression des ombres": (True, False, True, True),
        "sans enveloppe convexe": (True, True, False, True),
        "sans dedoublonnage": (True, True, True, False),
    }

    output_rows = []
    for name, (use_polarity, remove_shadows, use_convex_hull, deduplicate) in configurations.items():
        training = build_raw_features(
            dataset, use_polarity, remove_shadows, use_convex_hull
        )
        if deduplicate:
            training = remove_copies(training)

        model = classifier.fit_all(training)
        mae, exact = evaluate_counting(
            model, gt, args.test_dir,
            use_polarity=use_polarity,
            remove_shadows=remove_shadows,
            use_convex_hull=use_convex_hull,
        )
        classification = evaluate_objects(
            model, args.test_dir, args.ground_truth_objects,
            use_polarity=use_polarity,
            remove_shadows=remove_shadows,
            use_convex_hull=use_convex_hull,
        )
        output_rows.append({
            "configuration": name,
            "objets_entraînement": len(training),
            "MAE": round(mae, 3),
            "comptage_exact_%": round(exact, 2),
            "classification_objets_%": round(classification, 2),
        })
        print(output_rows[-1])

    table = pd.DataFrame(output_rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(f"\nTableau -> {output}")


if __name__ == "__main__":
    main()
