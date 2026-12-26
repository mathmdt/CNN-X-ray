"""Étape 6c — Rendu radiographique du corps et des mains.

Tout se passe sur UNE image de densité en niveaux de gris (0 = l'air, 255 = opaque) :
  1. chair : la silhouette (masque MediaPipe), floutée → fine sur les bords
  2. os    : les os de l'atlas (`bones.py`), posés sur les articulations et additionnés
  3. halo  : les os floutés, pour qu'ils irradient
  4. grain : le bruit du film
Puis une palette (dégradé de 256 couleurs) transforme densité → couleur, et on
mélange avec l'image normale selon `alpha` (le fondu du cadre).
"""

from functools import lru_cache

import cv2
import numpy as np

from xray.bones import build_atlas

FINGERS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]

# Palettes : dégradés [(densité, (R, V, B))], de l'air (noir) à l'os dense (blanc)
PALETTES = {
    "bleu":  [(0, (1, 2, 8)), (40, (12, 28, 78)), (95, (44, 84, 170)), (150, (120, 162, 226)), (205, (212, 230, 252)), (255, (255, 255, 255))],
    "film":  [(0, (0, 4, 14)), (40, (6, 32, 58)), (95, (32, 84, 112)), (150, (112, 158, 170)), (205, (206, 222, 212)), (255, (246, 248, 232))],
    "ambre": [(0, (8, 3, 0)), (40, (62, 26, 4)), (95, (150, 76, 16)), (150, (226, 146, 54)), (205, (255, 222, 160)), (255, (255, 252, 240))],
    "neon":  [(0, (0, 6, 4)), (40, (2, 50, 36)), (95, (8, 128, 84)), (150, (62, 212, 138)), (205, (184, 255, 208)), (255, (246, 255, 248))],
}


def _lut(stops):
    x = np.arange(256)
    pos = [p for p, _ in stops]
    rgb = [np.interp(x, pos, [c[k] for _, c in stops]) for k in range(3)]
    return np.stack(rgb[::-1], 1).astype(np.uint8).reshape(256, 1, 3)  # OpenCV veut du BGR


LUTS = {name: _lut(stops) for name, stops in PALETTES.items()}

# Main type (21 points, en unités « poignet → base du majeur »), doigts vers le haut.
# Sert quand le corps est trop loin pour que MediaPipe voie les doigts.
DEFAULT_HAND = np.array([
    (0, 0), (.28, -.18), (.50, -.42), (.66, -.66), (.80, -.86),
    (.26, -.96), (.32, -1.36), (.35, -1.60), (.37, -1.80), (0, -1), (.01, -1.46), (.01, -1.74), (.01, -1.95),
    (-.22, -.94), (-.27, -1.36), (-.30, -1.62), (-.32, -1.82), (-.42, -.82), (-.53, -1.12), (-.59, -1.32), (-.63, -1.49),
], np.float32)


def _lerp(a, b, t):
    return a + (b - a) * t


def _norm(v):
    return float(np.linalg.norm(v))


def _blur(img, sigma):
    """Flou large calculé au quart de la taille : bien plus rapide."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(0.5, sigma / 4))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=1)
def get_atlas():
    return build_atlas()


class XrayRenderer:
    def __init__(self):
        self.atlas = get_atlas()
        rng = np.random.default_rng(1)
        g = cv2.GaussianBlur(rng.normal(0, 1, (1200, 2000)).astype(np.float32), (0, 0), 0.8)
        self.grain = np.clip(g / g.std() * 2.2 + 5, 0, 14).astype(np.uint8)

    # ------------------------------------------------------------ poser un os

    def _bone(self, dst, name, a, b, px_mm, side=1.0, gap=0.0, gain=1.0):
        """Étire l'os `name` de `a` à `b`. Sa largeur suit `px_mm`, pas sa longueur :
        un bras tendu vers la caméra paraît plus court, mais pas plus fin."""
        a, b = _lerp(a, b, gap), _lerp(a, b, 1 - gap)
        d = b - a
        n = _norm(d)
        if n < 2:
            return
        sprite = self.atlas[name]
        length = LENGTHS[name]
        across = np.array([d[1], -d[0]]) / n * px_mm * side
        sprite.paste(dst, np.column_stack([across, d / length, a]), gain)

    # ------------------------------------------------------------ main

    def _hand(self, bones, P, elbow=None):
        """P : 21 points (21, 2). `elbow` : coude, s'il est connu."""
        s = _norm(P[9] - P[0])
        # de profil, poignet → majeur reste fiable ; de face vers la caméra, la largeur l'est plus
        s = max(s, _norm(P[5] - P[17]) * 1.25)
        if s < 8:
            return
        mm = s / 95.0  # poignet → base du majeur ≈ 95 mm

        # avant-bras : radius côté pouce, cubitus côté auriculaire
        fwd = P[9] - P[0]
        fwd = fwd / (_norm(fwd) + 1e-6)
        if elbow is None:
            elbow = P[0] - fwd * 255 * mm
        axis = elbow - P[0]
        axis = axis / (_norm(axis) + 1e-6)
        perp = np.array([-axis[1], axis[0]])
        if perp @ (P[5] - P[17]) < 0:
            perp = -perp  # perp pointe vers le pouce
        wrist = P[0] + axis * 6 * mm
        self._bone(bones, "radius", elbow + perp * 11 * mm - axis * 14 * mm, wrist + perp * 11 * mm, mm)
        self._bone(bones, "ulna", elbow - perp * 9 * mm - axis * 2 * mm, wrist - perp * 15 * mm, mm)

        # carpe : posé dans le repère de la paume (largeur index → auriculaire)
        across = (P[5] - P[17]) / 62.0
        if _norm(across) < 0.35 * mm:
            across = perp * 0.35 * mm
        self.atlas["carpus"].paste(bones, np.column_stack([across, (P[9] - P[0]) / 95.0, P[0]]))

        # métacarpes, phalanges
        self._bone(bones, "metacarpal", _lerp(P[1], P[0], .12), P[2], mm * 1.1, gap=.03)
        self._bone(bones, "phalanx", P[2], P[3], mm * 1.05, gap=.045)
        self._bone(bones, "tip", P[3], P[4], mm * 1.2, gap=.05)
        for f, w in zip(FINGERS[1:], (1.0, 1.05, 1.0, .88)):
            root = P[0] + across * {5: 17, 9: 5, 13: -7, 17: -17}[f[0]] + (P[f[0]] - P[0]) * .30
            self._bone(bones, "metacarpal", root, P[f[0]], mm * w, gap=.02)
            self._bone(bones, "phalanx", P[f[0]], P[f[1]], mm * w, gap=.045)
            self._bone(bones, "phalanx", P[f[1]], P[f[2]], mm * w * .86, gap=.055)
            self._bone(bones, "tip", P[f[2]], P[f[3]], mm * w, gap=.06)

    @staticmethod
    def _hand_flesh(flesh, P, forearm):
        """Silhouette dessinée de la main (le masque du corps perd souvent les doigts)."""
        s = max(_norm(P[9] - P[0]), _norm(P[5] - P[17]) * 1.25)
        if s < 8:
            return
        Q = np.round(P).astype(np.int32)
        cv2.fillPoly(flesh, [cv2.convexHull(Q[[0, 1, 2, 5, 9, 13, 17]])], 255, cv2.LINE_AA)
        for f, w in zip(FINGERS, (.27, .23, .23, .22, .19)):
            chain = Q[list(f)]
            cv2.polylines(flesh, [chain.reshape(-1, 1, 2)], False, 255, max(1, int(s * w)), cv2.LINE_AA)
        cv2.line(flesh, Q[0].tolist(), Q[2].tolist(), 255, max(1, int(s * .3)), cv2.LINE_AA)
        if forearm:
            d = P[0] - P[9]
            end = P[0] + d / (_norm(d) + 1e-6) * s * 2.8
            cv2.line(flesh, Q[0].tolist(), np.round(end).astype(int).tolist(), 255, max(1, int(s * .62)), cv2.LINE_AA)

    # ------------------------------------------------------------ corps

    def _body(self, bones, body, off, hands):
        """Dessine le squelette ; renvoie les mains (points) pas encore dessinées."""
        P = body.points - off
        V = body.visibility
        ok = lambda *ids: all(V[i] > 0.5 for i in ids)
        left_hands = list(hands)
        if not (V[11] > .3 and V[12] > .3):
            self._skull(bones, P, V, None)
            return left_hands

        mid = (P[11] + P[12]) / 2
        width = _norm(P[11] - P[12])
        head = (P[7] + P[8]) / 2
        # Hanches hors champ ou cachées : on les estime depuis les épaules et la tête
        if ok(23, 24):
            hip = (P[23] + P[24]) / 2
        else:
            down = np.array([-(P[11] - P[12])[1], (P[11] - P[12])[0]])
            down = down if down[1] > 0 else -down
            hip = mid + down / (_norm(down) + 1e-6) * max(width * 1.39, _norm(head - mid) * 1.9)
        spine = hip - mid
        length = _norm(spine)
        if length < 20:
            return left_hands
        spine_u = spine / length
        mm = max(length / 500.0, width / 360.0 * 0.8)  # pixels par millimètre

        # Repère du tronc : la largeur suit les épaules, sans s'écraser tout à fait de profil
        across = P[11] - P[12]
        if across[0] * spine_u[1] - across[1] * spine_u[0] < 0:
            across = -across
        min_w = 0.45 * 360 * mm
        if width < min_w:
            side = np.array([spine_u[1], -spine_u[0]])
            across = side * min_w
        T = np.column_stack([across / 360.0, spine / 500.0, mid])
        at = lambda x, y: T @ np.array([x, y, 1.0])

        self.atlas["torso"].paste(bones, T)
        skull_base = self._skull(bones, P, V, spine_u)

        # cou : 6 vertèbres entre la base du crâne et la première dorsale
        if skull_base is not None:
            bottom = at(0, -52)
            d = bottom - skull_base
            if d @ spine_u > 0:
                n = _norm(d) + 1e-6
                R = np.column_stack([np.array([d[1], -d[0]]) / n * mm, d / n * max(n / 6 / 14.5, .3 * mm)])
                for i in range(6):
                    self.atlas["neck"].paste(bones, np.column_stack([R, _lerp(skull_base, bottom, (i + .4) / 6)]), .85)

        for sh, el, wr, pk, ix in ((11, 13, 15, 17, 19), (12, 14, 16, 18, 20)):
            if not ok(sh, el):
                continue
            out = np.sign((P[sh] - mid) @ across) or 1
            self._bone(bones, "humerus", P[sh] - spine_u * 20 * mm, P[el], mm, side=out)
            if not ok(wr) and not left_hands:
                continue
            # à ce poignet correspond la main détectée la plus proche
            near = min(left_hands, key=lambda h: _norm(h[0] - P[wr]), default=None)
            if near is not None and _norm(near[0] - P[wr]) < 130 * mm:
                left_hands = [h for h in left_hands if h is not near]
                self._hand(bones, near, P[el])
            elif V[wr] > .6 and self._inside(body, pk, ix):
                tip = (P[pk] + P[ix]) / 2 - P[wr]
                if _norm(tip) < 1:
                    tip = P[wr] - P[el]
                self._hand(bones, self._default_hand(P[wr], tip, P[ix] - P[pk], mm), P[el])

        for hp, kn, an, he, toe, x in ((23, 25, 27, 29, 31, 92), (24, 26, 28, 30, 32, -92)):
            if not ok(hp, kn):
                continue
            out = np.sign((P[hp] - hip) @ across) or 1
            socket = at(abs(x) * out, 500)
            # la tête du fémur est décalée de 62 mm vers l'intérieur par rapport à l'os
            top = socket + across / (_norm(across) + 1e-6) * out * 55 * mm + spine_u * 10 * mm
            self._bone(bones, "femur", top, P[kn], mm, side=-out, gap=.005)
            if not ok(an):
                continue
            ax = P[an] - P[kn]
            perp = np.array([ax[1], -ax[0]]) / (_norm(ax) + 1e-6)
            perp = perp if perp @ across * out > 0 else -perp
            self._bone(bones, "tibia", P[kn] - perp * 5 * mm, P[an] - perp * 6 * mm, mm, gap=.02)
            self._bone(bones, "fibula", _lerp(P[kn], P[an], .06) + perp * 30 * mm, P[an] + perp * 20 * mm, mm)
            if ok(he, toe):
                fx = P[toe] - P[he]
                n = _norm(fx)
                if n > 5:
                    dn = np.array([-fx[1], fx[0]]) / n
                    dn = dn if dn @ ax > 0 else -dn
                    along = fx / n * max(n / 210, .45 * mm)
                    self.atlas["foot"].paste(bones, np.column_stack([along, dn * mm, P[an] + dn * 14 * mm]))
        return left_hands

    @staticmethod
    def _inside(body, *ids):
        """Les points sont-ils dans la silhouette ? Évite de dessiner une main cachée."""
        h, w = body.mask.shape
        for i in ids:
            x, y = body.points[i]
            if not (0 <= x < w and 0 <= y < h and body.mask[int(y), int(x)] > 100):
                return False
        return True

    @staticmethod
    def _default_hand(wrist, direction, across, mm):
        d = direction / (_norm(direction) + 1e-6)
        side = np.array([-d[1], d[0]])
        if side @ across < 0:
            side = -side
        s = 95 * mm
        return wrist + DEFAULT_HAND[:, :1] * side * s - DEFAULT_HAND[:, 1:] * d * s

    def _skull(self, bones, P, V, spine_u):
        """Pose le crâne sur le visage ; renvoie la base du crâne (départ du cou)."""
        if V[0] < .5:
            return None
        eyes, mouth, ears = (P[2] + P[5]) / 2, (P[9] + P[10]) / 2, (P[7] + P[8]) / 2
        # La distance entre oreilles rétrécit quand on tourne la tête, celle
        # yeux–bouche quand on la baisse : on garde l'indice le plus grand.
        ear_d, face_d = _norm(P[7] - P[8]), _norm(mouth - eyes)
        mm = max(ear_d / 138.0, face_d / 70.0)
        if mm < 0.02:
            return None
        x = P[7] - P[8] if ear_d > 0.5 * 138 * mm else P[2] - P[5]
        x = x / (_norm(x) + 1e-6)
        y = np.array([-x[1], x[0]])
        if y @ (mouth - eyes) < 0:
            y = -y
        if x[0] * y[1] - x[1] * y[0] < 0:
            x = -x
        # centre : entre les oreilles en largeur, à hauteur des yeux
        c = _lerp(ears, eyes, .35)
        c = c + y * ((eyes - c) @ y)
        squash = np.clip(ear_d / (138 * mm), .82, 1.0)
        self.atlas["skull"].paste(bones, np.column_stack([x * mm * squash, y * mm, c]))
        return c + y * 62 * mm

    # ------------------------------------------------------------ image finale

    def apply(self, frame, hands, body, rect, alpha, palette="bleu"):
        """Applique l'effet dans `rect` (x0, y0, x1, y1), mélangé selon `alpha`."""
        if alpha <= 0.0:
            return frame
        x0, y0, x1, y1 = rect
        roi = frame[y0:y1, x0:x1]
        h, w = roi.shape[:2]
        off = np.array([x0, y0], np.float32)
        H = [np.array([p[:2] for p in hand], np.float32) - off for hand in hands]

        # 1. Chair
        flesh = body.mask[y0:y1, x0:x1].copy() if body is not None else np.zeros((h, w), np.uint8)
        for P in H:
            self._hand_flesh(flesh, P, forearm=body is None)
        size = max(w, h)
        thick = _blur(flesh, size * .035)                          # épais au centre, fin au bord
        edge = cv2.GaussianBlur(flesh, (0, 0), 2.0)
        density = cv2.multiply(thick, edge, scale=.22 / 255)
        density = cv2.add(density, cv2.convertScaleAbs(edge, alpha=.045))

        # 2. Os
        bones = np.zeros((h, w), np.uint8)
        rest = H
        if body is not None:
            rest = self._body(bones, body, off, H)
        for P in rest:
            self._hand(bones, P)

        # 3. Halo, 4. grain
        density = cv2.add(density, bones)
        density = cv2.add(density, cv2.convertScaleAbs(_blur(bones, size * .012), alpha=.22))
        density = cv2.add(density, self.grain[:h, :w] if h <= 1200 and w <= 2000
                          else cv2.resize(self.grain, (w, h)))
        xray = cv2.applyColorMap(density, LUTS[palette])

        frame[y0:y1, x0:x1] = xray if alpha >= 1 else cv2.addWeighted(xray, alpha, roi, 1 - alpha, 0)
        return frame


# Longueur (mm) de chaque os long dans l'atlas
LENGTHS = {"humerus": 310, "radius": 240, "ulna": 250, "femur": 430, "tibia": 370, "fibula": 350,
           "metacarpal": 65, "phalanx": 42, "tip": 24}
