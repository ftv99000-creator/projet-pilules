"""Vérification manuelle des boîtes de détection."""
import cv2
import pandas as pd

from .counter import COLORS
from .shapes import CLASSES

COLUMNS = ["label", "x", "y", "width", "height"]


def initial_table(objects):
    """Prépare les détections pour l'éditeur de tableau."""
    if objects.empty:
        return pd.DataFrame({"label": pd.Series(dtype="str"),
                             **{k: pd.Series(dtype="int64") for k in COLUMNS[1:]}})
    return objects[COLUMNS].copy().reset_index(drop=True)


def validate(table, width, height):
    """Vérifie les étiquettes et les boîtes en coordonnées de pixels."""
    if table.empty:
        return initial_table(pd.DataFrame()), []
    result = table[COLUMNS].copy().reset_index(drop=True)
    numeric = result[COLUMNS[1:]].apply(pd.to_numeric, errors="coerce")
    valid = result["label"].isin(CLASSES) & numeric.notna().all(axis=1)
    valid &= (numeric.fillna(0) % 1 == 0).all(axis=1)
    valid &= (numeric.x >= 0) & (numeric.y >= 0) & (numeric.width > 0) & (numeric.height > 0)
    valid &= (numeric.x + numeric.width <= width) & (numeric.y + numeric.height <= height)
    invalid = [int(i) + 1 for i in result.index[~valid]]
    if invalid:
        return None, invalid
    result[COLUMNS[1:]] = numeric.astype("int64")
    return result, []


def draw(image, table, grid=False):
    """Affiche les boîtes numérotées, avec une grille facultative en pixels."""
    out = image.copy()
    h, w = out.shape[:2]
    if grid:
        for fraction in range(1, 10):
            x, y = round(w * fraction / 10), round(h * fraction / 10)
            cv2.line(out, (x, 0), (x, h - 1), (150, 150, 150), 1)
            cv2.line(out, (0, y), (w - 1, y), (150, 150, 150), 1)
            cv2.putText(out, str(x), (min(x + 2, w - 1), min(18, h - 1)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            cv2.putText(out, str(y), (2, max(12, y - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    for i, row in enumerate(table.itertuples(index=False), 1):
        x, y, bw, bh = int(row.x), int(row.y), int(row.width), int(row.height)
        colour = COLORS[row.label]
        cv2.rectangle(out, (x, y), (x + bw - 1, y + bh - 1), colour, 2)
        cv2.putText(out, str(i), (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, colour, 2)
    return out


def counts(table):
    return {"total": len(table), **{label: int((table.label == label).sum()) for label in CLASSES}}
