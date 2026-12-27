"""Pipeline complet : image -> comptage + classification + image annotée."""
import argparse
from pathlib import Path

import cv2
import pandas as pd

from . import classifier, segmentation, shapes

COLORS = {"ronde": (0, 200, 0), "ovale": (255, 100, 0), "capsule": (0, 0, 255)}


def process_image(path, model=None, method="auto", background="white",
                  min_area=None, save_dir=None, use_polarity=True,
                  remove_shadows=True, use_convex_hull=True):
    """Traite une image. model=None -> classification par règles.
    Retourne (DataFrame des objets, dict des décomptes, image annotée)."""
    img = segmentation.load_image(path)
    if min_area is None:   # aire minimale proportionnelle à la taille de l'image
        min_area = 0.002 * img.shape[0] * img.shape[1]
    mask, steps = segmentation.segment(
        img, method, background,
        use_polarity=use_polarity,
        remove_shadows=remove_shadows,
        use_convex_hull=use_convex_hull,
    )
    cnts = shapes.find_objects(mask, min_area, reject_border=True, max_frac=0.3)
    ms = [shapes.measure(c) for c in cnts]
    if model is not None:
        labels, probs = classifier.predict(model, ms)
    else:
        labels, probs = [shapes.classify_rules(m) for m in ms], [None] * len(ms)

    annotated = img.copy()
    for i, (c, m, lab) in enumerate(zip(cnts, ms, labels), 1):
        M = cv2.moments(c)
        m.update(id=i, label=lab, cx=M["m10"] / (M["m00"] + 1e-9), cy=M["m01"] / (M["m00"] + 1e-9))
        cv2.drawContours(annotated, [c], -1, COLORS[lab], 2)
        x, y, w, h = cv2.boundingRect(c)
        cv2.putText(annotated, str(i), (x, max(y - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[lab], 1)
    df = pd.DataFrame(ms)
    if len(df):
        df["proba"] = probs
    counts = {k: int(sum(l == k for l in labels)) for k in shapes.CLASSES}
    counts["total"] = len(cnts)

    if save_dir:  # F9 : sauvegarde de chaque étape
        out = Path(save_dir) / Path(path).stem
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "0_original.png"), img)
        for k, v in steps.items():
            cv2.imwrite(str(out / f"{k}.png"), v)
        cv2.imwrite(str(out / "annotee.png"), annotated)
        df.to_csv(out / "mesures.csv", index=False)
    return df, counts, annotated


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compte et classe les bonbons d'une image")
    ap.add_argument("image")
    ap.add_argument("--model", default="models/mlp.joblib", help="'none' pour les règles")
    ap.add_argument("--method", default="auto",
                    choices=["global", "otsu", "adaptatif", "saturation", "auto"])
    ap.add_argument("--background", default="white", choices=["white", "black"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-polarity", action="store_true")
    ap.add_argument("--no-shadow-removal", action="store_true")
    ap.add_argument("--no-convex-hull", action="store_true")
    a = ap.parse_args()
    mdl = None if a.model == "none" else classifier.load(a.model)
    _, counts, _ = process_image(
        a.image, mdl, a.method, a.background, save_dir=a.out,
        use_polarity=not a.no_polarity,
        remove_shadows=not a.no_shadow_removal,
        use_convex_hull=not a.no_convex_hull,
    )
    print(counts)
