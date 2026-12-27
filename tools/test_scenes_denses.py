"""Comptage sur scènes DENSES (objets serrés ou au contact) : avec et sans séparation des
objets collés (watershed). Génère les scènes (formes mélangées, vérité terrain connue), compte
avec le pipeline, affiche un tableau et enregistre une figure avant / après.
Usage : python tools/test_scenes_denses.py [--par-niveau 12]"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import segmentation, shapes  # noqa: E402

R = 22
NIVEAUX = {"1 : 3 à 8 objets, espacés": (range(3, 9), 22),
           "2 : 9 à 18 objets, serrés": (range(9, 19), 6),
           "3 : 19 à 30 objets, au contact": (range(19, 31), 0)}


def masque_forme(forme, cx, cy, ang):
    m = np.zeros((480, 640), np.uint8)
    if forme == "ronde":
        cv2.circle(m, (cx, cy), R, 255, -1)
    elif forme == "ovale":
        cv2.ellipse(m, (cx, cy), (int(R * 1.45), R), ang, 0, 360, 255, -1)
    else:
        a, L = np.radians(ang), R * 1.15
        p1 = (int(cx - L * np.cos(a)), int(cy - L * np.sin(a)))
        p2 = (int(cx + L * np.cos(a)), int(cy + L * np.sin(a)))
        cv2.line(m, p1, p2, 255, 2 * R * 8 // 10)
        cv2.circle(m, p1, R * 8 // 10, 255, -1); cv2.circle(m, p2, R * 8 // 10, 255, -1)
    return m


def scene(seed, n, ecart):
    """n objets sans chevauchement, écart minimal `ecart` pixels (0 = au contact)."""
    rng = np.random.default_rng(seed)
    img = np.full((480, 640, 3), 245, np.uint8)
    occupe = np.zeros((480, 640), np.uint8)
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ecart + 1,) * 2) if ecart else None
    places = 0
    for forme in rng.choice(["ronde", "ovale", "capsule"], size=n):
        for _ in range(400):
            cx, cy, ang = int(rng.integers(45, 595)), int(rng.integers(45, 435)), int(rng.integers(0, 180))
            m = masque_forme(forme, cx, cy, ang)
            if not ((cv2.dilate(m, noyau) if noyau is not None else m) & occupe).any():
                occupe |= m
                hsv = np.uint8([[[rng.integers(0, 180), rng.integers(150, 255), rng.integers(140, 230)]]])
                img[m > 0] = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
                places += 1
                break
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8), places


def compter(img, separer):
    ancien = segmentation.merge_and_fill
    segmentation.merge_and_fill = lambda m, **k: ancien(m, separer=separer)   # active / coupe le watershed
    try:
        masque, _ = segmentation.segment(img)
    finally:
        segmentation.merge_and_fill = ancien
    cnts = shapes.find_objects(masque, 0.002 * img.shape[0] * img.shape[1], reject_border=True, max_frac=0.3)
    return len(cnts), cnts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--par-niveau", type=int, default=12)
    a = ap.parse_args()
    lignes, exemple = [], None
    for niveau, (plage, ecart) in NIVEAUX.items():
        for sep in (False, True):
            err = []
            for s in range(a.par_niveau):
                n = list(plage)[s % len(plage)]
                img, vrai = scene(100 * s + n, n, ecart)
                c, cnts = compter(img, sep)
                err.append(c - vrai)
                if niveau.startswith("3") and s == 2:
                    exemple = exemple or {}
                    exemple[sep] = (img, cnts, vrai, c)
            e = np.array(err)
            lignes.append({"niveau": niveau, "watershed": "oui" if sep else "non", "scènes": a.par_niveau,
                           "MAE": round(float(np.abs(e).mean()), 2),
                           "comptage exact %": round(100 * float((e == 0).mean())),
                           "biais (compté - réel)": round(float(e.mean()), 2)})
    tab = pd.DataFrame(lignes)
    print(tab.to_string(index=False))
    Path("results").mkdir(exist_ok=True)
    tab.to_csv("results/scenes_denses_watershed.csv", index=False)
    if exemple:
        vues = []
        for sep, titre in ((False, "sans watershed"), (True, "avec watershed")):
            img, cnts, vrai, c = exemple[sep]
            v = img.copy(); cv2.drawContours(v, cnts, -1, (0, 0, 255), 2)
            cv2.putText(v, f"{titre} : {c} compte(s) pour {vrai} reels", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            vues.append(v)
        ok, buf = cv2.imencode(".png", np.hstack(vues))
        buf.tofile("results/scene_dense_avant_apres.png")
        print("Figure -> results/scene_dense_avant_apres.png")