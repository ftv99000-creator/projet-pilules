"""Sélection de contours par un classificateur classique entraîné sur des boîtes."""
from functools import lru_cache

import cv2
import joblib
import numpy as np

from . import edge_detection, ellipse_detection


def extract(image, edge_candidates=None, min_fraction=0.003):
    """Renvoie les contours candidats et leurs caractéristiques numériques."""
    h, w = image.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    if edge_candidates is None:
        edge_candidates = edge_detection.detect(image, return_candidates=True,
                                                min_area=min_fraction * h * w)
    proposals = [(s, c, 0) for s, c in edge_candidates]
    proposals += [(s, c, 1) for s, c in ellipse_detection.proposals(image, min_fraction)]
    proposals = sorted(proposals, key=lambda p: p[0], reverse=True)[:1500]
    features, contours = [], []
    for score, contour, source in proposals:
        c = np.rint(contour * scale).astype(np.int32)
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        if area < 10 or perimeter <= 0:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) <= 0:
            continue
        margin = max(3, round(min(bw, bh) * 0.12))
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(small.shape[1], x + bw + margin), min(small.shape[0], y + bh + margin)
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(mask, [c - np.array([[[x0, y0]]], np.int32)], -1, 255, -1)
        ring = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        inside, outside = mask > 0, (ring > 0) & (mask == 0)
        if not inside.any() or not outside.any():
            continue
        crop = lab[y0:y1, x0:x1]
        inner, outer = crop[inside], crop[outside]
        contrast = np.linalg.norm(inner.mean(axis=0) - outer.mean(axis=0))
        features.append([
            score, source, area / small.shape[0] / small.shape[1],
            max(rw, rh) / min(rw, rh), area / (rw * rh),
            4 * np.pi * area / perimeter ** 2, area / (bw * bh),
            contrast, *inner.std(axis=0), *outer.std(axis=0),
        ])
        contours.append(contour)
    features = np.asarray(features, dtype=np.float32).reshape(-1, 14)
    if not len(contours):
        return contours, np.empty((0, 20), np.float32)
    # Plusieurs seuils peuvent proposer le même objet. Leur accord renseigne
    # le sélecteur sur la stabilité du contour dans cette image.
    boxes = np.asarray([cv2.boundingRect(c) for c in contours], dtype=np.float32)
    boxes[:, 2:] += boxes[:, :2]
    left = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    right = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    intersection = np.maximum(right - left, 0).prod(axis=2)
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    iou = intersection / np.maximum(areas[:, None] + areas[None, :] - intersection, 1)
    np.fill_diagonal(iou, 0)
    neighbors = iou >= 0.6
    votes = neighbors.sum(axis=1)
    strong_votes = (iou >= 0.8).sum(axis=1)
    mean_score = (neighbors @ features[:, 0]) / np.maximum(votes, 1)
    other_source = (neighbors & (features[:, 1, None] != features[None, :, 1])).sum(axis=1)
    typical = max(float(np.median(areas)), 1)
    context = np.column_stack((np.log1p(votes), np.log1p(strong_votes), mean_score,
                               np.log1p(other_source), np.log(areas / typical),
                               iou.max(axis=1)))
    return contours, np.column_stack((features, context)).astype(np.float32)


def suppress(contours, probabilities, threshold, overlap=0.45):
    """Sélectionne les contours de forte probabilité sans doublons."""
    kept = []
    for i in np.argsort(-np.asarray(probabilities)):
        if probabilities[i] < threshold:
            break
        c = contours[i]
        area = cv2.contourArea(c)
        if area <= 0:
            continue
        duplicate = False
        for other in kept:
            intersection, _ = cv2.intersectConvexConvex(c, other)
            other_area = cv2.contourArea(other)
            if intersection / max(1, min(area, other_area)) > overlap:
                duplicate = True
                break
        if not duplicate:
            kept.append(c)
    return kept


def augment(base, contours, probabilities, threshold, min_relative=0.45):
    """Complète la référence avec des contours distincts de taille compatible."""
    kept = list(base)
    areas = [cv2.contourArea(c) for c in base if cv2.contourArea(c) > 0]
    typical = float(np.median(areas)) if areas else None
    for i in np.argsort(-np.asarray(probabilities)):
        if probabilities[i] < threshold:
            break
        c = contours[i]
        area = cv2.contourArea(c)
        if area <= 0 or (typical and not min_relative * typical <= area <= 2.2 * typical):
            continue
        if any(cv2.intersectConvexConvex(c, other)[0] / max(1, min(area, cv2.contourArea(other))) > 0.25
               for other in kept):
            continue
        kept.append(c)
    return kept


def split_merged(base, contours, probabilities, threshold=0.7):
    """Remplace un contour fusionné par plusieurs propositions distinctes."""
    result = []
    for original in base:
        area = cv2.contourArea(original)
        if area <= 0:
            result.append(original)
            continue
        options = []
        for c, probability in zip(contours, probabilities):
            ca = cv2.contourArea(c)
            if probability < threshold or not 0.2 * area <= ca <= 0.8 * area:
                continue
            intersection, _ = cv2.intersectConvexConvex(original, c)
            if intersection / ca >= 0.75:
                options.append((probability, c))
        pieces = []
        for _, c in sorted(options, key=lambda p: p[0], reverse=True):
            ca = cv2.contourArea(c)
            if any(cv2.intersectConvexConvex(c, other)[0] / max(1, min(ca, cv2.contourArea(other))) > 0.25
                   for other in pieces):
                continue
            pieces.append(c)
        coverage = sum(cv2.contourArea(c) for c in pieces) / area
        result.extend(pieces if len(pieces) >= 2 and 0.65 <= coverage <= 1.4 else [original])
    return result


def refine(base, contours, probabilities, margin=0.05):
    """Ajuste les contours existants avec des propositions mieux notées."""
    result = list(base)
    matches = []
    for i, original in enumerate(base):
        area = cv2.contourArea(original)
        options = []
        baseline_score = 0.4
        for c, p in zip(contours, probabilities):
            ca = cv2.contourArea(c)
            intersection, _ = cv2.intersectConvexConvex(original, c)
            iou = intersection / max(1, area + ca - intersection)
            if iou >= 0.8:
                baseline_score = max(baseline_score, float(p))
            if iou >= 0.35 and 0.55 * area <= ca <= 1.8 * area:
                options.append((float(p), iou, c))
        for p, iou, c in options:
            if p >= baseline_score + margin:
                matches.append((p - baseline_score, iou, i, c))
    changed = set()
    for _, _, i, c in sorted(matches, key=lambda m: (m[0], m[1]), reverse=True):
        if i in changed:
            continue
        area = cv2.contourArea(c)
        if any(j != i and cv2.intersectConvexConvex(c, other)[0] /
               max(1, min(area, cv2.contourArea(other))) > 0.4
               for j, other in enumerate(result)):
            continue
        result[i] = c
        changed.add(i)
    return result


@lru_cache(maxsize=1)
def load_detector(path="models/contours_separation.joblib"):
    return joblib.load(path)


def detect(image, min_area=None, model_path="models/contours_separation.joblib"):
    """Sépare certains contours multiseuils à l'aide du sélecteur entraîné."""
    h, w = image.shape[:2]
    fraction = 0.003 if min_area is None else min_area / (h * w)
    base, steps, raw = edge_detection.detect(image, return_steps=True,
                                            min_area=min_area, return_both=True)
    contours, features = extract(image, raw, fraction)
    settings = load_detector(model_path)
    probabilities = settings["model"].predict_proba(features)[:, 1] if len(features) else []
    result = split_merged(base, contours, probabilities, settings["threshold"])
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, result, -1, 255, -1)
    steps["masque_separation"] = mask
    return result, steps
