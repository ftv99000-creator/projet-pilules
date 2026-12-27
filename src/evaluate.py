"""Évaluation sur images/test avec ground_truth.csv (F10, F13).
Usage : python -m src.evaluate"""
import argparse
from pathlib import Path

import pandas as pd

from . import classifier
from .counter import process_image
from .shapes import CLASSES


def evaluate(model, gt, test_dir="images/test", **kw):
    rows = []
    for _, r in gt.iterrows():
        _, c, _ = process_image(Path(test_dir) / r["image"], model, **kw)
        row = {"image": r["image"], "total_reel": r["total"], "total_compte": c["total"]}
        for k in CLASSES:
            row[f"{k}_reel"], row[f"{k}_compte"] = r[k], c[k]
        rows.append(row)
    d = pd.DataFrame(rows)
    err = (d.total_compte - d.total_reel).abs()
    ok = sum(min(d[f"{k}_reel"][i], d[f"{k}_compte"][i]) for k in CLASSES for i in d.index)
    return {"MAE": err.mean(), "comptage_exact_%": 100 * (err == 0).mean(),
            "classification_%": 100 * ok / d.total_reel.sum()}, d


def confusion(model, test_dir="images/test", gt_file="ground_truth_objects.csv", **kw):
    """Matrice de confusion par objet : chaque objet détecté est associé à la boîte
    étiquetée qui contient son centre. Retourne None si le fichier n'existe pas."""
    if not Path(gt_file).exists():
        return None
    g = pd.read_csv(gt_file)
    pairs = []
    for img, boxes in g.groupby("image"):
        df, _, _ = process_image(Path(test_dir) / img, model, **kw)
        for _, o in df.iterrows():
            hit = boxes[(boxes.x1 <= o.cx) & (o.cx <= boxes.x2) & (boxes.y1 <= o.cy) & (o.cy <= boxes.y2)]
            if len(hit):
                pairs.append((hit.iloc[0].label, o.label))
    p = pd.DataFrame(pairs, columns=["reel", "predit"])
    return pd.crosstab(p.reel, p.predit).reindex(index=CLASSES, columns=CLASSES, fill_value=0)


THRESHOLD_METHODS = ["global", "otsu", "adaptatif", "saturation", "auto"]


def compare_threshold_methods(gt, test_dir="images/test", output=None):
    """Compare les méthodes de seuillage sur le comptage des objets."""
    rows = []
    for method in THRESHOLD_METHODS:
        res, _ = evaluate(None, gt, test_dir=test_dir, method=method)
        rows.append({
            "méthode": method,
            "MAE": round(res["MAE"], 3),
            "comptage_exact_%": round(res["comptage_exact_%"], 2),
        })
    table = pd.DataFrame(rows)
    if output:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Évalue la classification et les méthodes de seuillage")
    ap.add_argument("--test-dir", default="images/test")
    ap.add_argument("--gt", default="ground_truth.csv")
    ap.add_argument("--threshold-output", default="results/comparatif_seuillage.csv")
    args = ap.parse_args()

    gt = pd.read_csv(args.gt)
    model = classifier.load()
    for nom, m in [("MLP", model), ("Règles", None)]:
        res, detail = evaluate(m, gt, test_dir=args.test_dir)
        print(nom, {k: round(v, 2) for k, v in res.items()})
        detail.to_csv(f"results/evaluation_{nom}.csv", index=False)
        cm = confusion(m, test_dir=args.test_dir)
        if cm is not None:
            print(f"Matrice de confusion ({nom}) :\n{cm}")
            cm.to_csv(f"results/confusion_{nom}.csv")

    print("\nComparaison des méthodes de seuillage (comptage)")
    threshold_table = compare_threshold_methods(gt, test_dir=args.test_dir,
                                                 output=args.threshold_output)
    print(threshold_table.to_string(index=False))
    print(f"\nTableau -> {args.threshold_output}")
