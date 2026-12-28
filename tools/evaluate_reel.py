"""Comptage sur de vraies photos multi-pilules (images/reel_multi).
Usage : python tools/evaluate_reel.py"""
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classifier  # noqa: E402
from src.counter import process_image  # noqa: E402

DOSSIER = Path("photos_reelles/images/reel_multi")
SORTIE = Path("photos_reelles/results/reel_multi")


def main():
    SORTIE.mkdir(parents=True, exist_ok=True)
    modele = classifier.load()
    lignes = []
    for _, r in pd.read_csv(DOSSIER / "ground_truth.csv").iterrows():
        _, compte, annotee = process_image(DOSSIER / r["image"], modele, method="separation")
        cv2.imwrite(str(SORTIE / r["image"]), annotee)
        lignes.append({"image": r["image"], "reel": r["total"], "compte": compte["total"]})
    d = pd.DataFrame(lignes)
    erreur = (d.compte - d.reel).abs()
    d.to_csv(SORTIE / "detail.csv", index=False)
    print(d.to_string(index=False))
    print(f"\n{len(d)} photos, {d.reel.sum()} pilules | MAE {erreur.mean():.2f} | "
          f"comptage exact {100 * (erreur == 0).mean():.1f} %")


if __name__ == "__main__":
    main()
