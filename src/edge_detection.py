"""Propositions de pilules par contours à plusieurs seuils de gradient."""
import cv2
import numpy as np

from . import segmentation, shapes


def detect(image, return_steps=False, min_area=None, return_candidates=False, return_both=False):
    """Renvoie des contours convexes dans les coordonnées de l'image."""
    h, w = image.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    fraction = 0.003 if min_area is None else min_area / (h * w)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB)
    edge = np.zeros((sh, sw), np.uint8)
    maps = []
    for channel in cv2.split(lab):
        for low, high in ((25, 65), (50, 120), (85, 170)):
            e = cv2.Canny(channel, low, high)
            edge |= e
            maps.append(e)
    distance = cv2.distanceTransform(255 - edge, cv2.DIST_L2, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidates = []

    def propose(contour):
        hull = cv2.convexHull(contour)
        area = cv2.contourArea(hull)
        if not fraction * sh * sw <= area <= 0.3 * sh * sw or len(hull) < 5:
            return
        x, y, bw, bh = cv2.boundingRect(hull)
        if x <= 1 or y <= 1 or x + bw >= sw - 1 or y + bh >= sh - 1:
            return
        (_, _), (a, b), _ = cv2.fitEllipse(hull)
        if min(a, b) <= 0 or max(a, b) / min(a, b) > 4.5:
            return
        ellipse_area = np.pi * a * b / 4
        fit = min(area, ellipse_area) / max(area, ellipse_area)
        if fit < 0.72:
            return
        points = hull.reshape(-1, 2)
        # Échantillonne les côtés pour mesurer le soutien du gradient.
        samples = []
        for p, q in zip(points, np.roll(points, -1, axis=0)):
            n = max(1, int(np.linalg.norm(q - p) / 2))
            samples.extend(np.linspace(p, q, n, endpoint=False))
        xy = np.rint(samples).astype(int)
        support = float(np.mean(distance[xy[:, 1], xy[:, 0]] <= 2.0))
        if support < 0.48:
            return
        candidates.append((0.7 * support + 0.3 * fit, hull))

    for e in maps:
        closed = cv2.morphologyEx(e, cv2.MORPH_CLOSE, kernel)
        closed = cv2.dilate(closed, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if len(contour) >= 5:
                propose(contour)

    # Ajoute les propositions du masque local pour les bords peu contrastés.
    mask, steps = segmentation.segment(small)
    for contour in shapes.find_objects(mask, fraction * sh * sw, True, 0.3):
        propose(contour)

    raw = [(score, np.rint(c / scale).astype(np.int32)) for score, c in candidates]
    if return_candidates:
        return raw

    kept = []
    for score, hull in sorted(candidates, key=lambda item: item[0], reverse=True):
        area = cv2.contourArea(hull)
        duplicate = False
        for other in kept:
            intersection, _ = cv2.intersectConvexConvex(hull, other)
            other_area = cv2.contourArea(other)
            union = area + other_area - intersection
            if intersection / max(union, 1) > 0.35 or intersection / min(area, other_area) > 0.7:
                duplicate = True
                break
        if not duplicate:
            kept.append(hull)
    contours = [np.rint(c / scale).astype(np.int32) for c in kept]
    if not return_steps:
        return (contours, raw) if return_both else contours
    steps = {name: cv2.resize(value, (w, h), interpolation=cv2.INTER_NEAREST)
             for name, value in steps.items()}
    steps["gradients"] = cv2.resize(edge, (w, h), interpolation=cv2.INTER_NEAREST)
    result_mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(result_mask, contours, -1, 255, -1)
    steps["masque_multiseuil"] = result_mask
    return (contours, steps, raw) if return_both else (contours, steps)
