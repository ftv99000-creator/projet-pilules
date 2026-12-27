"""Génère un jeu synthétique multi-objets et sa vérité terrain.

Les niveaux suivent une difficulté croissante :
- niveau 1 : 3 à 8 objets
- niveau 2 : 9 à 18 objets
- niveau 3 : 19 à 30 objets

Usage :
python tools/make_multi_object.py
"""
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classifier, segmentation, shapes  # noqa: E402


RNG = np.random.default_rng(2024)
WIDTH, HEIGHT = 900, 700
CLASSES = ["ronde", "ovale", "capsule"]


def random_color():
    return tuple(int(v) for v in RNG.integers(70, 221, size=3))


def draw_object(image, shape, cx, cy, angle, radius, color):
    angle = math.radians(angle)
    if shape == "ronde":
        cv2.circle(image, (cx, cy), radius, color, -1)
        return
    if shape == "ovale":
        cv2.ellipse(
            image,
            (cx, cy),
            (int(radius * 1.55), radius),
            math.degrees(angle),
            0,
            360,
            color,
            -1,
        )
        return

    length = radius * 2.5
    dx = int(math.cos(angle) * length / 2)
    dy = int(math.sin(angle) * length / 2)
    p1 = (cx - dx, cy - dy)
    p2 = (cx + dx, cy + dy)
    cv2.line(image, p1, p2, color, radius * 2, cv2.LINE_AA)
    cv2.circle(image, p1, radius, color, -1, cv2.LINE_AA)
    cv2.circle(image, p2, radius, color, -1, cv2.LINE_AA)


def make_image(objects, level):
    image = np.full((HEIGHT, WIDTH, 3), 245, np.uint8)
    placed = []
    position_truth = []

    for shape in objects:
        radius = int(RNG.integers(16, 24))
        for _ in range(500):
            cx = int(RNG.integers(60, WIDTH - 60))
            cy = int(RNG.integers(60, HEIGHT - 60))
            if all(
                (cx - px) ** 2 + (cy - py) ** 2
                > (radius + pr + (8 if level == 1 else 3)) ** 2
                for px, py, pr in placed
            ):
                break
        else:
            continue

        angle = int(RNG.integers(0, 180))
        color = random_color()
        draw_object(image, shape, cx, cy, angle, radius, color)
        placed.append((cx, cy, radius))
        position_truth.append((shape, cx, cy))

    if level == 2:
        gradient = np.linspace(1.0, 0.82, WIDTH)[None, :, None]
        image = np.clip(image * gradient, 0, 255).astype(np.uint8)
    elif level == 3:
        gradient = np.linspace(0.88, 1.0, WIDTH)[None, :, None]
        image = np.clip(image * gradient, 0, 255).astype(np.uint8)

    image = cv2.GaussianBlur(image, (3, 3), 0)
    noise = RNG.normal(0, 2.5, image.shape).astype(np.int16).clip(-8, 8)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    image = np.clip(image, 0, 255).astype(np.uint8)
    return image, position_truth


def main():
    root = Path("images/multi_object")
    train_dir = root / "train"
    test_dir = root / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    ground_rows = []
    object_rows = []

    # Images d'entraînement géométriquement simples : une forme par photo.
    for shape_index, shape in enumerate(CLASSES):
        shape_dir = train_dir / shape
        shape_dir.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            image, truth = make_image([shape] * 12, level=1)
            cv2.imwrite(str(shape_dir / f"{shape}_{i:02d}.jpg"), image)

    # 15 images de test : cinq par niveau.
    for level, minimum, maximum in ((1, 3, 8), (2, 9, 18), (3, 19, 30)):
        for i in range(5):
            count = int(RNG.integers(minimum, maximum + 1))
            objects = list(RNG.choice(CLASSES, size=count))
            image, truth = make_image(objects, level)
            name = f"multi_niveau{level}_{i + 1:02d}.jpg"
            cv2.imwrite(str(test_dir / name), image)

            ground_rows.append({
                "image": name,
                "level": level,
                "total": len(truth),
                "ronde": sum(shape == "ronde" for shape, _, _ in truth),
                "ovale": sum(shape == "ovale" for shape, _, _ in truth),
                "capsule": sum(shape == "capsule" for shape, _, _ in truth),
            })
            for shape, cx, cy in truth:
                object_rows.append({
                    "image": name,
                    "label": shape,
                    "cx": cx,
                    "cy": cy,
                })

    ground = pd.DataFrame(ground_rows)
    ground.to_csv(root / "ground_truth.csv", index=False)
    pd.DataFrame(object_rows).to_csv(root / "ground_truth_objects.csv", index=False)
    print(ground.to_string(index=False))
    print(f"\n{len(ground_rows)} images, {len(object_rows)} objets")
    print(f"Vérité terrain -> {root / 'ground_truth.csv'}")
    print(f"Vérité objet -> {root / 'ground_truth_objects.csv'}")

    training_rows = []
    for shape in CLASSES:
        for image_path in sorted((train_dir / shape).glob("*.jpg")):
            image = cv2.imread(str(image_path))
            mask, _ = segmentation.segment(image)
            contours = shapes.find_objects(
                mask,
                0.002 * image.shape[0] * image.shape[1],
                reject_border=True,
                max_frac=0.3,
            )
            for contour in contours:
                training_rows.append({
                    **shapes.measure(contour),
                    "label": shape,
                    "image": image_path.name,
                })

    training = pd.DataFrame(training_rows)
    model = classifier.fit_all(training)
    classifier.save(model, "models/multi_object_mlp.joblib")
    print(
        f"Modèle multi-objets -> models/multi_object_mlp.joblib "
        f"({len(training)} objets d'entraînement)"
    )


if __name__ == "__main__":
    main()
