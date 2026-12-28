"""Diagnostic de la détection sur les images de test.
Pour chaque image : à gauche les détections (couleurs) et les boîtes étiquetées (jaune),
à droite le masque noir et blanc utilisé par le programme.
Usage : python tools/debug_eval.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classifier, segmentation
from src.counter import process_image

g = pd.read_csv("ground_truth_objects.csv")
model = classifier.load()
out = Path("results/debug")
out.mkdir(parents=True, exist_ok=True)

for i, (img, boxes) in enumerate(g.groupby("image")):
    path = Path("images/test") / img
    df, _, ann = process_image(path, model, method="auto")

    # masque utilisé par le programme (mêmes réglages que process_image)
    mask, _ = segmentation.segment(segmentation.load_image(path))
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    # boîtes de la vérité terrain en jaune
    for _, b in boxes.iterrows():
        cv2.rectangle(ann, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 255, 255), 3)

    # côte à côte, ramenés à la même hauteur (480 px)
    def fit(im):
        h, w = im.shape[:2]
        return cv2.resize(im, (int(w * 480 / h), 480))
    combo = np.hstack([fit(ann), fit(mask_bgr)])

    nom = out / f"{i:02d}.png"
    ok, buf = cv2.imencode(".png", combo)
    if ok:
        buf.tofile(str(nom))

    aires = sorted(df.area.round().astype(int).tolist(), reverse=True)[:4] if len(df) else []
    h, w = ann.shape[:2]
    print(f"{i:02d}", img[:28], f"| image {w}x{h}", "| réel", len(boxes),
          "| détecté", len(df), "| aires", aires, "| écrit" if ok else "| ÉCHEC")