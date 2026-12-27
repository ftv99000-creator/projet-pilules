"""Étapes 1-3 : prétraitement, seuillage, morphologie (méthodes classiques)."""
import cv2
import numpy as np


def load_image(path):
    """Charge une image couleur (BGR)."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Image illisible : {path}")
    return img


def preprocess(img, blur_ksize=5):
    """Retourne (gris, saturation, hsv) après flou gaussien (réduit le bruit)."""
    blurred = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    return gray, hsv[:, :, 1], hsv


def threshold_all(gray, sat, background="white"):
    """Calcule les 4 seuillages du cahier des charges (F2) pour les comparer.

    background='white' : objets plus sombres que le fond -> THRESH_BINARY_INV.
    background='black' : objets plus clairs que le fond  -> THRESH_BINARY.
    Le canal Saturation est indépendant du fond (fond blanc/noir = saturation ~0).
    """
    t = cv2.THRESH_BINARY_INV if background == "white" else cv2.THRESH_BINARY
    out = {}
    out["global"] = cv2.threshold(gray, 127, 255, t)[1]
    out["otsu"] = cv2.threshold(gray, 0, 255, t + cv2.THRESH_OTSU)[1]
    out["adaptatif"] = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, t, 51, 8)
    out["saturation"] = cv2.threshold(
        sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return out


def clean_mask(mask, ksize=5, iterations=1):
    """Ouverture (supprime le bruit) puis fermeture (bouche les reflets)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=iterations)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=iterations)


def morphology_demo(mask, ksize=5):
    """Les 4 opérations de base (F3), pour illustrer dans le notebook."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return {
        "erosion": cv2.erode(mask, k),
        "dilatation": cv2.dilate(mask, k),
        "ouverture": cv2.morphologyEx(mask, cv2.MORPH_OPEN, k),
        "fermeture": cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k),
    }


def local_mask(img, min_contrast=18, frac=0.6,
               use_polarity=True, remove_shadows=True):
    """Masque robuste à l'éclairage inégal et aux ombres.
    1. fond local = médiane très large (sur image réduite), soustrait de l'image ;
    2. seuillage Otsu de l'écart (avec un contraste minimal) ;
    3. pour chaque tache : on garde les pixels du même signe que l'objet (plus clair
       OU plus sombre que le fond) et dont l'écart dépasse 60 % de l'écart typique
       de l'objet -> contour net, sans halo ;
    4. une tache plus sombre que le fond, collée à une tache plus claire et plus
       contrastée, est une OMBRE : elle est supprimée."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    h, w = blur.shape[:2]
    small = cv2.resize(blur, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(int(0.5 * min(small.shape[:2])) | 1, 5)     # noyau impair, ~50 % de l'image
    bg = cv2.merge([cv2.medianBlur(c, k) for c in cv2.split(small)])
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    d3 = blur.astype(np.float32) - bg.astype(np.float32)
    diff = np.abs(d3).max(axis=2)                       # écart max sur B, G, R
    signed = d3.mean(axis=2)                            # > 0 : plus clair que le fond
    thr = max(cv2.threshold(diff.astype(np.uint8), 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0], min_contrast)
    mask = ((diff > thr) * 255).astype(np.uint8)

    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    comps = []                                          # (indice, polarité, écart typique)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if area < 30:
            continue
        sub = lab[y:y + bh, x:x + bw] == i
        d = diff[y:y + bh, x:x + bw]
        p = float(np.percentile(d[sub], 90))
        pol = np.sign(np.median(signed[y:y + bh, x:x + bw][sub & (d >= p)])) or 1.0
        comps.append((i, pol, p))

    if remove_shadows and len(comps) <= 60:             # suppression des ombres
        grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
        bright = [(i, p) for i, pol, p in comps if pol > 0]
        zones = [(cv2.dilate((lab == i).astype(np.uint8), grow), p) for i, p in bright]
        comps = [(i, pol, p) for i, pol, p in comps
                 if pol > 0 or not any(z[lab == i].any() and pb > 1.3 * p for z, pb in zones)]

    out = np.zeros_like(mask)
    for i, pol, p in comps:
        x, y, bw, bh, _ = st[i]
        sub = lab[y:y + bh, x:x + bw] == i
        keep = sub & (diff[y:y + bh, x:x + bw] > max(thr, frac * p))
        if use_polarity:
            keep = keep & (signed[y:y + bh, x:x + bw] * pol > 0)
        out[y:y + bh, x:x + bw][keep] = 255
    return cv2.medianBlur(out, 7)                       # lisse le contour


def _solidite(comp):
    """Aire du plus grand contour / aire de son enveloppe convexe (1 = parfaitement convexe)."""
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    return cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1)


def separer_objets_colles(comp, seuil=0.6, min_rel=0.25, min_solidite=0.9):
    """Sépare les objets qui se touchent dans UNE tache (masque 0/255) par la méthode du
    watershed sur la transformée de distance.
    1. transformée de distance : chaque pixel reçoit sa distance au fond ; le centre d'un objet
       arrondi est un sommet, la jonction entre deux objets collés est un « col » plus bas ;
    2. marqueurs : zones dont la distance dépasse `seuil` x la distance maximale (60 %) ; si
       elles forment au moins deux morceaux, il y a plusieurs objets ;
    3. watershed : on fait grandir les marqueurs jusqu'à se rencontrer, ce qui trace la coupure.
    Une pilule allongée ou en forme de cacahuète n'est pas coupée (son sommet est une crête
    continue, ou son col reste large). Retourne la liste des masques (1 seul si rien à couper)."""
    dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    dmax = float(dist.max())
    if dmax < 4:
        return [comp]
    n, lab = cv2.connectedComponents((dist > seuil * dmax).astype(np.uint8))
    aires = {i: int((lab == i).sum()) for i in range(1, n)}
    gardes = [i for i, a in aires.items() if a >= min_rel * max(aires.values())]
    if len(gardes) < 2:
        return [comp]
    marqueurs = np.zeros(comp.shape, np.int32)
    for k, i in enumerate(gardes, 1):
        marqueurs[lab == i] = k
    marqueurs[comp == 0] = len(gardes) + 1                   # le fond
    cv2.watershed(cv2.cvtColor(comp, cv2.COLOR_GRAY2BGR), marqueurs)
    noyau = np.ones((3, 3), np.uint8)
    pieces = []
    for k in range(1, len(gardes) + 1):
        p = ((marqueurs == k) & (comp > 0)).astype(np.uint8) * 255
        pieces.append(cv2.erode(p, noyau))                   # écarte les pièces de 2 px (pas de recollage)
    pieces = [p for p in pieces if p.any()]
    # garde-fou : de vrais objets collés donnent des pièces convexes ; des pièces avec des
    # encoches signalent une coupure à travers du texte imprimé ou une bande -> on ne coupe pas
    if any(_solidite(p) < min_solidite for p in pieces):
        return [comp]
    return pieces


def merge_and_fill(mask, gap=17, max_ratio=1.2, separer=True):
    """Régularise le masque :
    - objets collés : séparés par watershed (si `separer`) ;
    - chaque objet est remplacé par son ENVELOPPE CONVEXE : les trous et encoches (texte
      imprimé, reflets) sont remplis, la forme mesurée devient stable ;
    - des taches distantes de moins de `gap` pixels (pilule coupée par un trait, ombre
      détachée) sont fusionnées SEULEMENT si leur enveloppe commune est presque pleine
      (aire <= max_ratio x somme des aires) : deux bonbons voisins restent distincts.
    Les pièces issues d'une séparation par watershed ne sont jamais refusionnées."""
    n0, lab0, st, _ = cv2.connectedComponentsWithStats(mask)
    pieces, labp, origine, nb_pieces = {}, np.zeros(mask.shape, np.int32), {}, {}
    pid = 0
    for i in range(1, n0):
        x, y, bw, bh, _ = st[i]
        x0, y0 = max(x - 1, 0), max(y - 1, 0)
        x1, y1 = min(x + bw + 1, mask.shape[1]), min(y + bh + 1, mask.shape[0])
        comp = ((lab0[y0:y1, x0:x1] == i).astype(np.uint8)) * 255
        liste = separer_objets_colles(comp) if separer else [comp]
        nb_pieces[i] = len(liste)
        for p in liste:
            pid += 1
            labp[y0:y1, x0:x1][p > 0] = pid
            pieces[pid] = (p, x0, y0)
            origine[pid] = i

    def dessiner(out, p):
        sous, x0, y0 = pieces[p]
        if nb_pieces[origine[p]] > 1:                        # pièce issue du watershed : forme conservée,
            cs, _ = cv2.findContours(sous, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # trous remplis
            cv2.drawContours(out, cs, -1, 255, -1, offset=(x0, y0))
        else:                                                # objet seul : enveloppe convexe
            pts = cv2.findNonZero(sous)
            cv2.fillConvexPoly(out, cv2.convexHull(pts) + np.array([[x0, y0]], dtype=np.int32), 255)

    hulls = {p: cv2.convexHull(cv2.findNonZero(pieces[p][0])) + np.array([[pieces[p][1], pieces[p][2]]], dtype=np.int32)
             for p in pieces}
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
    n1, lab1 = cv2.connectedComponents(cv2.dilate(mask, grow))
    out = np.zeros_like(mask)
    for g in range(1, n1):
        ids = [p for p in np.unique(labp[(lab1 == g) & (labp > 0)]) if p > 0]
        freres = len({origine[p] for p in ids}) < len(ids)   # deux pièces issues d'un même collage
        if len(ids) > 1 and not freres:
            union = cv2.convexHull(np.vstack([hulls[p] for p in ids]))
            if cv2.contourArea(union) <= max_ratio * sum(cv2.contourArea(hulls[p]) for p in ids):
                cv2.fillConvexPoly(out, union, 255)
                continue
        for p in ids:
            dessiner(out, p)
    return out


def segment(img, method="auto", background="white", ksize=7,
            use_polarity=True, remove_shadows=True, use_convex_hull=True):
    """Pipeline de segmentation complet. Retourne (masque propre, étapes).
    method='auto' : fond local (recommandé) ; sinon global/otsu/adaptatif/saturation."""
    gray, sat, _ = preprocess(img)
    masks = threshold_all(gray, sat, background)
    masks["auto"] = local_mask(img, use_polarity=use_polarity,
                               remove_shadows=remove_shadows)
    raw = masks[method]
    clean = clean_mask(raw, ksize)
    if method == "auto" and use_convex_hull:
        clean = merge_and_fill(clean)
    steps = {"gris": gray, "saturation": sat, f"seuil_{method}": raw, "masque": clean}
    steps.update({f"seuil_{k}": v for k, v in masks.items() if k != method})
    return clean, steps