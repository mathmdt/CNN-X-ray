"""Étape 4 — Rendu du squelette façon radiographie.

On construit l'effet en couches, uniquement dans la zone du cadre :
  1. fond     : l'image en gris, très assombrie, teintée bleu-vert (film radio)
  2. chair    : silhouette de la main, gris translucide et flou
  3. os       : phalanges, métacarpes, carpe, radius et cubitus, blanc
  4. lueur    : les os floutés puis ajoutés, pour qu'ils irradient
Puis on mélange avec l'image normale selon `alpha` (le fondu du cadre).
"""

import cv2
import numpy as np

FINGERS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
BASES = [1, 5, 9, 13, 17]

# Palettes (BGR, multiplicateurs par canal) : fond, chair, lueur des os
PALETTES = {
    "radio": {"bg": (1.00, 0.92, 0.70), "flesh": (0.95, 0.90, 0.80), "glow": (1.00, 0.97, 0.85)},
    "neon":  {"bg": (0.80, 1.00, 0.55), "flesh": (0.70, 1.00, 0.60), "glow": (0.55, 1.00, 0.45)},
    "ambre": {"bg": (0.45, 0.75, 1.00), "flesh": (0.55, 0.80, 1.00), "glow": (0.40, 0.80, 1.00)},
}


def _p(hand, i, ox, oy):
    return np.array([hand[i][0] - ox, hand[i][1] - oy], dtype=np.float32)


def _ipt(v):
    return int(round(float(v[0]))), int(round(float(v[1])))


def _lerp(a, b, t):
    return a + (b - a) * t


def _bone(layer, a, b, t, shrink=0.08):
    """Un os : un trait, plus épais aux deux bouts (comme une vraie phalange)."""
    a2, b2 = _lerp(a, b, shrink), _lerp(a, b, 1 - shrink)  # petit espace aux articulations
    t = max(1, int(t))
    cv2.line(layer, _ipt(a2), _ipt(b2), 255, t, cv2.LINE_AA)
    r = max(1, int(t * 0.7))
    cv2.circle(layer, _ipt(a2), r, 255, -1, cv2.LINE_AA)
    cv2.circle(layer, _ipt(b2), r, 255, -1, cv2.LINE_AA)


def _tint(gray, mult):
    b, g, r = (cv2.convertScaleAbs(gray, alpha=m) for m in mult)
    return cv2.merge([b, g, r])


def _blur_small(img, k):
    """Flou large calculé au quart de la taille : bien plus rapide."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    k = max(3, (k // 4) | 1)
    small = cv2.GaussianBlur(small, (k, k), 0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def draw_skeleton(bones, flesh, hand, ox, oy):
    """Dessine os et chair d'une main sur deux calques (niveaux de gris)."""
    P = [_p(hand, i, ox, oy) for i in range(21)]
    s = float(np.linalg.norm(P[9] - P[0]))  # taille de la main à l'écran
    if s < 10:
        return
    bt = s * 0.055   # épaisseur d'un os
    ft = s * 0.34    # épaisseur d'un doigt

    # --- Chair : paume remplie + doigts épais ---
    palm = np.array([_ipt(P[i]) for i in (0, 1, 5, 9, 13, 17)], dtype=np.int32)
    cv2.fillPoly(flesh, [palm], 255, cv2.LINE_AA)
    cv2.fillPoly(flesh, [cv2.convexHull(palm)], 255, cv2.LINE_AA)
    for f in FINGERS:
        chain = [0] + list(f) if f[0] == 1 else list(f)
        for a, b in zip(chain, chain[1:]):
            cv2.line(flesh, _ipt(P[a]), _ipt(P[b]), 255, int(ft), cv2.LINE_AA)
        cv2.circle(flesh, _ipt(P[f[-1]]), int(ft * 0.5), 255, -1, cv2.LINE_AA)
    # avant-bras, qui sort du bas de la main
    down = P[0] - P[9]
    down = down / (np.linalg.norm(down) + 1e-6)
    cv2.line(flesh, _ipt(P[0]), _ipt(P[0] + down * s * 1.6), 255, int(s * 0.75), cv2.LINE_AA)

    # --- Os du carpe : petit amas autour du poignet ---
    for base in BASES:
        c = _lerp(P[0], P[base], 0.18)
        cv2.circle(bones, _ipt(c), max(1, int(bt * 0.9)), 200, -1, cv2.LINE_AA)
    cv2.circle(bones, _ipt(_lerp(P[0], P[9], 0.08)), max(1, int(bt * 1.0)), 200, -1, cv2.LINE_AA)

    # --- Métacarpes : du carpe jusqu'à la base de chaque doigt ---
    _bone(bones, _lerp(P[0], P[1], 0.25), P[2], bt * 1.05)  # pouce : 1 → 2
    for base in (5, 9, 13, 17):
        _bone(bones, _lerp(P[0], P[base], 0.25), P[base], bt * 1.05)

    # --- Phalanges ---
    _bone(bones, P[2], P[3], bt)
    _bone(bones, P[3], P[4], bt * 0.85)
    for f in FINGERS[1:]:
        _bone(bones, P[f[0]], P[f[1]], bt)
        _bone(bones, P[f[1]], P[f[2]], bt * 0.9)
        _bone(bones, P[f[2]], P[f[3]], bt * 0.8)

    # --- Radius et cubitus : deux os de l'avant-bras ---
    perp = np.array([-down[1], down[0]], dtype=np.float32)
    for side in (-1, 1):
        start = P[0] + perp * side * s * 0.14 + down * s * 0.12
        _bone(bones, start, start + down * s * 1.6, bt * 1.4, shrink=0.0)


def apply_xray(frame, hands, rect, alpha: float, palette: str = "radio"):
    """Applique l'effet dans `rect` (x0, y0, x1, y1), mélangé selon `alpha`."""
    if alpha <= 0.0:
        return frame
    pal = PALETTES[palette]
    x0, y0, x1, y1 = rect
    roi = frame[y0:y1, x0:x1]
    h, w = roi.shape[:2]

    # 1. Fond : gris assombri, teinté
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=0.22, beta=6)
    xray = _tint(gray, pal["bg"])

    bones = np.zeros((h, w), np.uint8)
    flesh = np.zeros((h, w), np.uint8)
    for hand in hands:
        draw_skeleton(bones, flesh, hand, x0, y0)

    # 2. Chair : flou doux, ajoutée en gris translucide
    flesh = _blur_small(flesh, int(max(w, h) * 0.03))
    xray = cv2.add(xray, _tint(cv2.convertScaleAbs(flesh, alpha=0.30), pal["flesh"]))

    # 3 + 4. Lueur des os (floutée), puis les os nets par-dessus
    glow = _blur_small(bones, int(max(w, h) * 0.04))
    xray = cv2.add(xray, _tint(cv2.convertScaleAbs(glow, alpha=0.55), pal["glow"]))
    xray = cv2.add(xray, cv2.merge([cv2.convertScaleAbs(bones, alpha=0.7)] * 3))

    # Fondu avec l'image normale
    frame[y0:y1, x0:x1] = cv2.addWeighted(xray, alpha, roi, 1.0 - alpha, 0)
    return frame
