"""Importe le jeu Shape_Medicine (export Roboflow, format YOLO) dans le projet.

1. Sur la page du jeu : Dataset > Download Dataset > format "YOLOv8" (ou YOLOv11) > zip.
2. Dézipper dans data/shape_medicine/ (data.yaml est cherché dans les sous-dossiers).
3. python tools/import_shape_medicine.py

Sorties :
  features.csv               mesures + forme de chaque pilule (train + valid) -> entraînement du MLP
  images/test/ + ground_truth.csv      images d'évaluation et décomptes par forme
  ground_truth_objects.csv   boîtes étiquetées (pour la matrice de confusion)
Les classes triangle / polygon / square tablet sont ignorées (hors sujet : ronde/ovale/capsule)."""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import segmentation, shapes  # noqa: E402

# A VÉRIFIER en regardant quelques images : "tablet" = comprimé rond ?
MAP = {"tablet": "ronde", "oval tablet": "ovale", "capsule": "capsule"}
IMG_EXT = {".jpg", ".jpeg", ".png"}


def read_boxes(label_file, names, W, H):
    """Lignes YOLO 'classe cx cy w h' (normalisées) -> [(nom, x1, y1, x2, y2)]."""
    out = []
    for line in label_file.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, w, h = (float(v) for v in p[1:5])
        out.append((names[int(p[0])], int((cx - w / 2) * W), int((cy - h / 2) * H),
                    int((cx + w / 2) * W), int((cy + h / 2) * H)))
    return out


def contour_for_box(cnts, box):
    """Parmi les contours détectés par le pipeline, retourne celui dont le centre est
    dans la boîte étiquetée (le plus grand s'il y en a plusieurs), sinon None."""
    _, x1, y1, x2, y2 = box
    best = None
    for c in cnts:
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            if best is None or cv2.contourArea(c) > cv2.contourArea(best):
                best = c
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/shape_medicine")
    a = ap.parse_args()
    src = Path(a.src)
    if not (src / "data.yaml").exists():   # cherche data.yaml dans les sous-dossiers
        found = list(src.rglob("data.yaml"))
        if not found:
            sys.exit(f"data.yaml introuvable dans {src}")
        src = found[0].parent
    print("Jeu trouvé dans :", src)
    names = yaml.safe_load((src / "data.yaml").read_text())["names"]
    names = list(names.values()) if isinstance(names, dict) else names
    print("Classes du jeu :", names)

    # ---------- 1. Mesures d'entraînement (splits train + valid) ----------
    rows, skipped = [], 0
    for split in ("train", "valid"):
        for lab in sorted((src / split / "labels").glob("*.txt")):
            img_p = next((p for p in (src / split / "images").glob(lab.stem + ".*")
                          if p.suffix.lower() in IMG_EXT), None)
            if img_p is None:
                continue
            img = cv2.imread(str(img_p)); H, W = img.shape[:2]
            # MÊME segmentation que le programme de comptage -> mesures d'entraînement cohérentes
            mask, _ = segmentation.segment(img)
            cnts = shapes.find_objects(mask, 0.002 * H * W, reject_border=True, max_frac=0.3)
            for name, x1, y1, x2, y2 in read_boxes(lab, names, W, H):
                if name not in MAP:
                    continue
                c = contour_for_box(cnts, (name, x1, y1, x2, y2))
                if c is None:
                    skipped += 1
                    continue
                bx, by, bw, bh = cv2.boundingRect(c)
                rows.append({**shapes.measure(c), "label": MAP[name], "image": img_p.name,
                             "path": str(img_p), "bx": bx, "by": by, "bw": bw, "bh": bh})
    df = pd.DataFrame(rows)
    # Roboflow ajoute des copies augmentées (retournées / tournées) : même pilule, mêmes mesures.
    # On garde un exemplaire par pilule pour ne pas gonfler artificiellement l'entraînement.
    df["source"] = df["image"].str.split(".rf.").str[0]
    df = df.sort_values(["source", "label", "area"]).reset_index(drop=True)
    copie = (df["source"].eq(df["source"].shift()) & df["label"].eq(df["label"].shift())
             & ((df["area"] - df["area"].shift()).abs() / df["area"] < 0.03)
             & ((df["aspect"] - df["aspect"].shift()).abs() < 0.08))
    n0 = len(df)
    df = df[~copie].drop(columns="source")
    print(f"{n0 - len(df)} copies augmentées supprimées")
    df.to_csv("features.csv", index=False)
    print(f"features.csv : {len(df)} objets ({skipped} boîtes sans contour détecté)")
    print(df["label"].value_counts().to_string())

    # ---------- 2. Images d'évaluation (split test, ou valid à défaut) ----------
    split = "test" if (src / "test" / "labels").exists() else "valid"
    out = Path("images/test"); out.mkdir(parents=True, exist_ok=True)
    gt, gto = [], []
    for lab in sorted((src / split / "labels").glob("*.txt")):
        img_p = next((p for p in (src / split / "images").glob(lab.stem + ".*")
                      if p.suffix.lower() in IMG_EXT), None)
        if img_p is None:
            continue
        H, W = cv2.imread(str(img_p)).shape[:2]
        boxes = read_boxes(lab, names, W, H)
        if not boxes or any(b[0] not in MAP for b in boxes):
            continue  # image avec une classe ignorée : écartée pour garder un décompte juste
        shutil.copy(img_p, out / img_p.name)
        labs = [MAP[b[0]] for b in boxes]
        gt.append({"image": img_p.name, "total": len(labs),
                   **{k: labs.count(k) for k in shapes.CLASSES}})
        gto += [{"image": img_p.name, "label": MAP[n], "x1": x1, "y1": y1, "x2": x2, "y2": y2}
                for n, x1, y1, x2, y2 in boxes]
    pd.DataFrame(gt).to_csv("ground_truth.csv", index=False)
    pd.DataFrame(gto).to_csv("ground_truth_objects.csv", index=False)
    print(f"Évaluation (split '{split}') : {len(gt)} images -> images/test, ground_truth.csv")


if __name__ == "__main__":
    main()