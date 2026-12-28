"""Complète les contours multiseuils par des ellipses soutenues par le gradient."""
import cv2
import numpy as np

from . import edge_detection


def _ellipse_points(ellipse, count=96):
    (cx, cy), (width, height), angle = ellipse
    t = np.linspace(0, 2 * np.pi, count, endpoint=False)
    rotation = np.deg2rad(angle)
    u, v = width / 2 * np.cos(t), height / 2 * np.sin(t)
    return np.column_stack((cx + u * np.cos(rotation) - v * np.sin(rotation),
                            cy + u * np.sin(rotation) + v * np.cos(rotation)))


def proposals(image, min_fraction=0.003):
    """Produit des ellipses candidates avec leur soutien de bord."""
    h, w = image.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB)
    maps = [cv2.Canny(channel, low, high)
            for channel in cv2.split(lab) for low, high in ((15, 40), (35, 90))]
    combined = np.maximum.reduce(maps)
    distance = cv2.distanceTransform(255 - combined, cv2.DIST_L2, 3)
    lab_float = lab.astype(np.float32)
    candidates = []

    def evaluate(points):
        if len(points) < 12:
            return
        try:
            ellipse = cv2.fitEllipse(points.astype(np.float32).reshape(-1, 1, 2))
        except cv2.error:
            return
        (cx, cy), (a, b), angle = ellipse
        if not np.isfinite([cx, cy, a, b, angle]).all():
            return
        area = np.pi * a * b / 4
        if (min(a, b) < 8 or max(a, b) / min(a, b) > 4.5
                or not min_fraction * sh * sw <= area <= 0.25 * sh * sw):
            return
        boundary = _ellipse_points(ellipse)
        xy = np.rint(boundary).astype(int)
        if (xy[:, 0].min() < 2 or xy[:, 0].max() >= sw - 2
                or xy[:, 1].min() < 2 or xy[:, 1].max() >= sh - 2):
            return
        support = float(np.mean(distance[xy[:, 1], xy[:, 0]] <= 2))
        if support < 0.65:
            return
        center = np.array([cx, cy])
        direction = boundary - center
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1)
        inner = np.rint(boundary - 3 * direction).astype(int)
        outer = np.rint(boundary + 3 * direction).astype(int)
        inner[:, 0] = np.clip(inner[:, 0], 0, sw - 1)
        inner[:, 1] = np.clip(inner[:, 1], 0, sh - 1)
        outer[:, 0] = np.clip(outer[:, 0], 0, sw - 1)
        outer[:, 1] = np.clip(outer[:, 1], 0, sh - 1)
        contrast = np.linalg.norm(lab_float[inner[:, 1], inner[:, 0]]
                                  - lab_float[outer[:, 1], outer[:, 0]], axis=1)
        contrast_support = float(np.mean(contrast >= 10))
        if contrast_support < 0.55:
            return
        hull = cv2.convexHull(xy.astype(np.int32).reshape(-1, 1, 2))
        candidates.append((0.55 * support + 0.45 * contrast_support, hull))

    for edge in maps:
        contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            points = contour.reshape(-1, 2)
            n = len(points)
            if n < 30:
                continue
            evaluate(points)
            # Les arcs partiels permettent de proposer des objets qui se touchent.
            if n >= 70:
                for length in (int(n * 0.35), int(n * 0.55)):
                    for start in range(0, n - length + 1, max(1, length // 2)):
                        evaluate(points[start:start + length])
    return [(score, np.rint(c / scale).astype(np.int32)) for score, c in candidates]


def detect(image, threshold=0.8):
    """Ajoute les ellipses bien soutenues et peu couvertes par les contours existants."""
    return combine(edge_detection.detect(image), proposals(image), threshold)


def combine(base, extra, threshold):
    """Écarte les ellipses qui recouvrent déjà un contour retenu."""
    kept = list(base)
    for score, candidate in sorted(extra, key=lambda item: item[0], reverse=True):
        if score < threshold:
            break
        area = cv2.contourArea(candidate)
        if area <= 0:
            continue
        overlaps = False
        for other in kept:
            intersection, _ = cv2.intersectConvexConvex(candidate, other)
            other_area = cv2.contourArea(other)
            if intersection / max(1, min(area, other_area)) > 0.3:
                overlaps = True
                break
        if not overlaps:
            kept.append(candidate)
    return kept
