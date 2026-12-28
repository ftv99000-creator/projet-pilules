"""Évaluation des photos réelles, avec validation impaire et test pair fixes.

La variante sans suppression des ombres a été choisie sur les neuf photos impaires.
Le test ne permet pas de lancer le balayage.
"""
import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import segmentation, shapes  # noqa: E402

DATA = Path("photos_reelles/images/reel_multi")


def evaluate(split, sweep=False):
    if sweep and split != "validation":
        raise ValueError("Le balayage est réservé à la validation.")
    truth = pd.read_csv(DATA / "ground_truth.csv")
    parity = 1 if split == "validation" else 0
    truth = truth[truth.image.map(lambda n: int(Path(n).stem.split("_")[-1]) % 2 == parity)]
    rows = []
    for _, row in truth.iterrows():
        image = segmentation.load_image(DATA / row.image)
        h, w = image.shape[:2]

        def record(mask, name):
            count = len(shapes.find_objects(mask, 0.003 * h * w, True, 0.3))
            rows.append(dict(image=row.image, reel=row.total, methode=name, compte=count))

        for shadows, name in ((True, "auto"), (False, "sans_suppression_ombres")):
            mask, _ = segmentation.segment(image, remove_shadows=shadows)
            record(mask, name)
        if sweep:
            for contrast, fraction in ((12, 0.6), (18, 0.6), (25, 0.6),
                                       (18, 0.75), (25, 0.75), (32, 0.75)):
                for shadows in (True, False):
                    raw = segmentation.local_mask(image, min_contrast=contrast, frac=fraction,
                                                  remove_shadows=shadows)
                    for kernel in (3, 7, 11):
                        clean = segmentation.clean_mask(raw, kernel)
                        for watershed in (False, True):
                            mask = segmentation.merge_and_fill(clean, separer=watershed)
                            name = (f"local_c{contrast}_f{fraction:g}_o{int(shadows)}"
                                    f"_k{kernel}_w{int(watershed)}")
                            record(mask, name)
        print(f"{split} {row.image} terminé", flush=True)
    detail = pd.DataFrame(rows)
    detail["erreur"] = (detail.compte - detail.reel).abs()
    detail["exact"] = detail.erreur == 0
    summary = detail.groupby("methode").agg(
        photos=("image", "count"), MAE=("erreur", "mean"),
        exact_pct=("exact", lambda s: 100 * s.mean()),
    ).sort_values(["MAE", "exact_pct"], ascending=[True, False])
    return detail, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--sweep", action="store_true", help="Balayage sur la validation seulement")
    parser.add_argument("--output", type=Path, default=Path("results/real_detection"))
    args = parser.parse_args()
    if args.sweep and args.split != "validation":
        parser.error("Le balayage est réservé à la validation.")
    cv2.setNumThreads(1)
    detail, summary = evaluate(args.split, args.sweep)
    args.output.mkdir(parents=True, exist_ok=True)
    suffix = args.split + ("_sweep" if args.sweep else "")
    detail.to_csv(args.output / f"detail_{suffix}.csv", index=False)
    summary.to_csv(args.output / f"resume_{suffix}.csv")
    print(summary.head(12).to_string())


if __name__ == "__main__":
    main()
