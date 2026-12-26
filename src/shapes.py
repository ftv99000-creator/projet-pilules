"""Étapes 4-6 : contours, filtrage, mesures et classification par règles."""
import math
import cv2
import numpy as np

FEATURES = ["aspect", "circularity", "extent"]
CLASSES = ["ronde", "ovale", "capsule"]


def find_objects(mask, min_area=150, reject_border=False, max_frac=None):
    """findContours (RETR_EXTERNAL) + filtres : aire minimale (F4), et en option
    rejet des objets collés au bord de l'image et des objets trop grands (fond)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = mask.shape[:2]
    out = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area or (max_frac and area > max_frac * H * W):
            continue
        if reject_border:
            x, y, w, h = cv2.boundingRect(c)
            if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
                continue
        out.append(c)
    return out


def end_profile(cnt, fracs=(0.10, 0.25)):
    """Largeur de la pilule à 10 % et à 25 % de sa longueur depuis chaque extrémité,
    relative à sa largeur maximale (moyenne des deux extrémités).
    Ellipse : ~0,60 et ~0,87 ; capsule (bouts en demi-cercle, côtés droits) : ~0,87 et ~1,0.
    Mesure la « rondeur des bouts », indépendante de la taille et de l'orientation."""
    x, y, bw, bh = cv2.boundingRect(cnt)
    canvas = np.zeros((bh + 2, bw + 2), np.uint8)
    cv2.fillPoly(canvas, [cnt - np.array([x - 1, y - 1])], 255)
    ys, xs = np.nonzero(canvas)
    p = np.column_stack([xs, ys]).astype(np.float64)
    p -= p.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(p.T))
    e1 = vecs[:, np.argmax(vals)]
    e2 = np.array([-e1[1], e1[0]])
    u, v = p @ e1, p @ e2
    L = u.max() - u.min()
    wmax = np.ptp(v) + 1
    out = []
    for f in fracs:
        ws = []
        for centre in (u.min() + f * L, u.max() - f * L):
            sel = np.abs(u - centre) <= 0.02 * L + 0.5
            ws.append((np.ptp(v[sel]) + 1) if sel.any() else wmax)
        out.append(float(np.mean(ws) / wmax))
    return out


def measure(cnt):
    """Mesures d'un contour (F6)."""
    area = cv2.contourArea(cnt)
    perim = cv2.arcLength(cnt, True)
    (_, _), (w, h), _ = cv2.minAreaRect(cnt)
    long_, short = max(w, h), max(min(w, h), 1e-6)
    e10, e25 = end_profile(cnt)
    return {
        "area": area,
        "perimeter": perim,
        "circularity": 4 * math.pi * area / (perim ** 2 + 1e-9),
        "aspect": long_ / short,
        "extent": area / (w * h + 1e-9),
        "end10": e10,
        "end25": e25,
    }


def classify_rules(m):
    """Méthode de référence (cahier des charges §8.3), seuils à calibrer."""
    a, e = m["aspect"], m["extent"]
    if a < 1.2:
        return "ronde"
    if a > 1.8:
        return "capsule"
    return "capsule" if e > 0.85 else "ovale"