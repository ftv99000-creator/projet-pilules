"""Génère de fausses photos de bonbons (fond blanc) pour tester le pipeline
AVANT d'avoir de vraies photos. À remplacer par vos images réelles.
Usage : python tools/make_synthetic.py"""
import csv
import math
from pathlib import Path

import cv2
import numpy as np

rng = np.random.default_rng(0)
W, H, R = 640, 480, 22  # taille image, "rayon" de base des bonbons


def random_color():
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(150, 255), rng.integers(150, 240)]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def draw(img, shape, cx, cy, ang, col):
    ell = lambda m: cv2.ellipse(img, (cx, cy), (int(R * m), R), ang, 0, 360, col, -1)
    if shape == "ronde":
        cv2.circle(img, (cx, cy), R, col, -1)
    elif shape == "ovale":
        ell(1.45)
    else:  # capsule = rectangle + 2 demi-cercles (rapport ~2.3)
        L, a = R * 1.15, math.radians(ang)
        dx, dy = L * math.cos(a), L * math.sin(a)
        p1, p2 = (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy))
        cv2.line(img, p1, p2, col, 2 * R * 8 // 10)
        cv2.circle(img, p1, R * 8 // 10, col, -1)
        cv2.circle(img, p2, R * 8 // 10, col, -1)


def make_image(shapes_list, lighting=False):
    img = np.full((H, W, 3), 245, np.uint8)
    placed = []
    for shape in shapes_list:
        for _ in range(200):  # placement sans chevauchement
            cx, cy = int(rng.integers(60, W - 60)), int(rng.integers(60, H - 60))
            if all((cx - x) ** 2 + (cy - y) ** 2 > (3.2 * R) ** 2 for x, y in placed):
                placed.append((cx, cy)); break
        else:
            continue
        draw(img, shape, cx, cy, int(rng.integers(0, 180)), random_color())
    if lighting:  # niveau 2 : dégradé de lumière
        g = np.linspace(1.0, 0.8, W)[None, :, None]
        img = np.clip(img * g, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8), len(placed)


def main():
    CL = ["ronde", "ovale", "capsule"]
    for cls in CL:  # entraînement : 1 forme par photo
        d = Path("images/train") / cls; d.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            img, _ = make_image([cls] * 18)
            cv2.imwrite(str(d / f"{cls}_{i:02d}.jpg"), img)
    Path("images/test").mkdir(parents=True, exist_ok=True)
    with open("ground_truth.csv", "w", newline="") as f:  # test : formes mélangées
        w = csv.writer(f); w.writerow(["image", "total", *CL])
        for i in range(1, 17):
            lst = list(rng.choice(CL, size=int(rng.integers(6, 22))))
            img, n = make_image(lst, lighting=i > 8)
            placed = lst[:n]
            name = f"candies_{i:02d}.jpg"
            cv2.imwrite(f"images/test/{name}", img)
            w.writerow([name, n, *[placed.count(c) for c in CL]])


if __name__ == "__main__":
    main()
