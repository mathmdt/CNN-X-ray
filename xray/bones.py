"""Étape 6b — L'atlas d'os : chaque os est dessiné UNE fois, en haute qualité.

Pourquoi un atlas ? Dessiner un beau crâne prend du temps. On le calcule donc au
démarrage, puis à chaque frame on ne fait que le déplacer / tourner / étirer
(transformation affine), ce qui est très rapide.

Ce qui fait « vraie radio » : un os est un tube creux. Les rayons X traversent
plus de matière sur ses BORDS que dans son centre, donc le contour est plus
clair que l'intérieur. C'est ce que calcule `shell`, avec la distance au bord.

Unité : le millimètre. Chaque os est une image de densité (0 = rien, 255 = opaque).
"""

import cv2
import numpy as np

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- outils

def smooth(pts, n=3):
    """Arrondit un polygone fermé (algorithme de Chaikin : on coupe les coins)."""
    p = np.asarray(pts, np.float32)
    for _ in range(n):
        q = np.roll(p, -1, axis=0)
        p = np.stack([0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q], 1).reshape(-1, 2)
    return p


def curve(pts, n=60):
    """Courbe lisse passant près des points donnés (polynôme de degré ≤ 3)."""
    p = np.asarray(pts, np.float32)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t, u = t / t[-1], np.linspace(0, 1, n)
    deg = min(3, len(p) - 1)
    return np.stack([np.polyval(np.polyfit(t, p[:, k], deg), u) for k in (0, 1)], 1)


class Sprite:
    """Image de densité en mm, avec des versions réduites (mipmaps) anti-crénelage."""

    def __init__(self, x0, y0, x1, y1, res):
        self.x0, self.y0, self.res = x0, y0, res
        self.d = np.zeros((int((y1 - y0) * res), int((x1 - x0) * res)), np.float32)

    def _px(self, pts):
        p = (np.asarray(pts, np.float32) - (self.x0, self.y0)) * self.res
        return np.round(p * 16).astype(np.int32)  # 4 bits de sous-pixel

    def mask(self, pts):
        m = np.zeros(self.d.shape, np.uint8)
        cv2.fillPoly(m, [self._px(pts)], 255, cv2.LINE_AA, 4)
        return m

    def stroke(self, pts, width):
        m = np.zeros(self.d.shape, np.uint8)
        cv2.polylines(m, [self._px(pts)], False, 255, max(1, int(width * self.res)),
                      cv2.LINE_AA, 4)
        return m

    def shell(self, m, rim, core, wall):
        """Tube creux : densité `rim` au bord, `core` au centre, paroi de `wall` mm."""
        dist = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5) / self.res
        dens = core + (rim - core) * np.exp(-(((dist - wall * 0.6) / wall) ** 2))
        self.d += dens * cv2.GaussianBlur(m, (0, 0), max(0.3 * self.res, 0.6)) / 255
        return self

    def poly(self, pts, rim, core, wall, rounds=3):
        return self.shell(self.mask(smooth(pts, rounds)), rim, core, wall)

    def haze(self, pts, value, blur):
        """Tissu mou : tache floue."""
        self.d += value * cv2.GaussianBlur(self.mask(smooth(pts)), (0, 0), blur * self.res) / 255.0
        return self

    def carve(self, pts, keep, blur, rounds=3):
        """Cavité (orbite, nez…) : on ne garde que `keep` × la densité."""
        m = cv2.GaussianBlur(self.mask(smooth(pts, rounds)), (0, 0), blur * self.res) / 255.0
        self.d *= 1 - (1 - keep) * m
        return self

    def done(self, grain=0.10):
        """Texture spongieuse de l'os, puis calcul des mipmaps."""
        noise = RNG.normal(0, 1, self.d.shape).astype(np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), 0.55 * self.res)
        noise /= noise.std() + 1e-6
        img = np.clip(self.d * (1 + grain * noise), 0, 255).astype(np.uint8)
        self.mips = [(img, self.res)]
        while min(img.shape) > 12:
            img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
            self.mips.append((img, self.mips[-1][1] / 2))
        del self.d
        return self

    def paste(self, dst, A, gain=1.0):
        """Ajoute l'os sur `dst`. A (2×3) envoie des mm vers les pixels de `dst`."""
        A = np.asarray(A, np.float32)
        scale = max(np.linalg.norm(A[:, 0]), np.linalg.norm(A[:, 1]))
        if not np.isfinite(A).all() or scale < 1e-3:
            return
        img, _ = next((m for m in reversed(self.mips) if m[1] >= scale), self.mips[0])
        h, w = img.shape
        fx, fy = self.mips[0][0].shape[1] / self.res / w, self.mips[0][0].shape[0] / self.res / h
        # pixel du sprite → mm → pixel de dst
        M = np.column_stack([A[:, 0] * fx, A[:, 1] * fy, A[:, :2] @ (self.x0, self.y0) + A[:, 2]])
        c = M @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]], np.float32)
        x0, y0 = np.maximum(np.floor(c.min(1)), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(c.max(1)) + 1, (dst.shape[1], dst.shape[0])).astype(int)
        if x1 <= x0 or y1 <= y0:
            return  # hors du cadre
        M[:, 2] -= (x0, y0)
        patch = cv2.warpAffine(img, M, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR)
        if gain != 1.0:
            patch = cv2.convertScaleAbs(patch, alpha=gain)
        roi = dst[y0:y1, x0:x1]
        cv2.add(roi, patch, roi)  # les densités s'ADDITIONNENT, comme sur une radio


# ---------------------------------------------------------------- os longs

def long_bone(length, left, right, rim=165, core=80, wall=2.2, res=3.0, extra=None):
    """Os long vertical, de (0, 0) à (0, length).

    `left` / `right` : profils [(t, demi-largeur en mm)], t de 0 à 1 le long de l'os.
    """
    t = np.linspace(0, 1, 120)
    wl = np.interp(t, *zip(*left))
    wr = np.interp(t, *zip(*right))
    k = np.hanning(13); k /= k.sum()
    wl, wr = (np.convolve(np.pad(w, 6, "edge"), k, "valid") for w in (wl, wr))
    cap = np.sqrt(np.clip(np.minimum(t, 1 - t) / 0.035, 0, 1))  # bouts arrondis
    pts = np.r_[np.c_[-wl * cap, t * length], np.c_[wr * cap, t * length][::-1]]
    m = max(wl.max(), wr.max()) + 6
    if extra is not None:
        m = max(m, np.abs(np.asarray(extra)[:, 0]).max() + 6)
    s = Sprite(-m, -length * 0.08 - 4, m, length * 1.06 + 4, res)
    mask = s.mask(pts)
    if extra is not None:
        mask = cv2.max(mask, s.mask(smooth(extra)))
    return s.shell(mask, rim, core, wall).done(0.05)


def build_long_bones():
    sym = lambda p: (p, p)
    return {
        "humerus": long_bone(310, [(0, 20), (.07, 22), (.16, 13), (.5, 10), (.8, 12), (.93, 27), (1, 20)],
                             [(0, 14), (.07, 21), (.16, 13), (.5, 10), (.8, 12), (.93, 30), (1, 21)]),
        "radius": long_bone(240, *sym([(0, 10), (.05, 11), (.1, 7), (.2, 8), (.6, 7), (.85, 10), (.96, 16), (1, 14)]), wall=1.8),
        "ulna": long_bone(250, *sym([(0, 12), (.08, 13), (.16, 9), (.5, 6.5), (.85, 5), (.95, 8), (1, 6)]), wall=1.8),
        # fémur : la tête et le col partent vers l'intérieur (x > 0)
        "femur": long_bone(430, [(0, 17), (.06, 22), (.14, 17), (.5, 14), (.8, 17), (.93, 38), (.99, 34), (1, 24)],
                           [(0, 8), (.06, 14), (.14, 18), (.5, 14), (.8, 17), (.93, 40), (.99, 36), (1, 24)],
                           wall=3, res=2.4,
                           extra=[(-6, 14), (14, 8), (26, -10), (44, -22), (62, -12), (64, 8), (48, 22), (32, 26), (14, 58), (-4, 50)]),
        "tibia": long_bone(370, *sym([(0, 30), (.03, 38), (.09, 30), (.2, 15), (.6, 11), (.88, 15), (.97, 24), (1, 22)]), wall=2.8, res=2.4),
        "fibula": long_bone(350, *sym([(0, 7), (.04, 10), (.12, 5.5), (.8, 5.5), (.94, 11), (1, 6)]), wall=1.7),
        "metacarpal": long_bone(65, *sym([(0, 6.5), (.08, 7.5), (.25, 4.6), (.6, 4), (.8, 5.4), (.93, 7.8), (1, 6)]), wall=1.1, res=8),
        "phalanx": long_bone(42, *sym([(0, 7), (.08, 7.8), (.28, 5), (.65, 4.2), (.85, 5.6), (.95, 6), (1, 4.8)]), wall=1.1, res=8),
        "tip": long_bone(24, *sym([(0, 5.6), (.1, 6.2), (.35, 3.4), (.7, 2.6), (.87, 4.3), (.96, 4), (1, 2.4)]), wall=1.0, res=10),
    }


# ---------------------------------------------------------------- crâne (de face)

def build_skull():
    """Origine : milieu des oreilles (≈ ligne des yeux). y vers le bas."""
    s = Sprite(-95, -120, 95, 140, 3.0)
    mx = lambda p: [(-x, y) for x, y in p]
    # boîte crânienne : paroi épaisse et brillante, plus étroite aux tempes
    s.poly([(0, -108), (36, -104), (62, -84), (74, -50), (73, -18), (64, 6), (62, 26), (44, 42), (0, 46),
            (-44, 42), (-62, 26), (-64, 6), (-73, -18), (-74, -50), (-62, -84), (-36, -104)], 165, 58, 3.4)
    s.carve([(-50, 24), (50, 24), (44, 54), (-44, 54)], 0.45, 4)           # le plancher du crâne s'estompe
    s.haze([(-40, -80), (40, -80), (52, -30), (-52, -30)], 20, 16)        # épaisseur du cerveau
    # base du crâne et rochers (zone très dense derrière les orbites)
    s.haze([(-58, 14), (-20, 22), (20, 22), (58, 14), (50, 40), (-50, 40)], 55, 5)
    # massif facial : pommettes puis maxillaire, qui descend jusqu'aux dents
    s.poly([(-54, 10), (0, -6), (54, 10), (57, 28), (40, 42), (31, 56), (27, 72), (-27, 72), (-31, 56), (-40, 42), (-57, 28)],
           62, 44, 4)
    # mandibule : branches montantes, angle, puis corps plein jusqu'aux racines
    ramus = [(63, 30), (57, 27), (51, 32), (47, 52), (33, 72)]
    outer = [(16, 114), (36, 104), (53, 82), (61, 56)]
    s.poly(ramus + [(0, 79)] + mx(ramus)[::-1] + mx(outer)[::-1] + outer, 125, 62, 2.8, 3)
    for side in (1, -1):
        f = (lambda p: p) if side == 1 else mx
        # orbites : plutôt carrées, inclinées vers l'extérieur
        orbit = f([(11, 0), (16, -13), (36, -16), (50, -8), (52, 8), (44, 20), (26, 21), (13, 13)])
        s.carve(orbit, 0.38, 2.6, 2)
        o = smooth(orbit, 2)
        s.shell(s.stroke(np.vstack([o, o[:1]]), 2.6), 62, 50, 1.5)
        s.d += 0.16 * cv2.GaussianBlur(s.stroke(curve(f([(10, -14), (32, -21), (54, -9)])), 5), (0, 0), 7)  # arcade
        # arcade zygomatique
        s.shell(s.stroke(curve(f([(46, 26), (57, 27), (66, 20)])), 5), 45, 28, 1.6)
        # sinus maxillaire, plus sombre
        s.carve(f([(15, 32), (32, 27), (38, 36), (28, 52), (17, 50)]), 0.55, 3)
    # sinus frontal, fosses nasales, cloison, cornets
    s.carve([(-16, -26), (-7, -35), (0, -28), (7, -35), (16, -26), (8, -17), (-8, -17)], 0.6, 1.8)
    s.carve([(0, 4), (6, 14), (13, 36), (9, 48), (-9, 48), (-13, 36), (-6, 14)], 0.35, 1.8)
    s.shell(s.stroke([(0, 4), (0.8, 26), (0, 48)], 2.0), 70, 60, 1)
    for x in (-1, 1):
        s.haze([(x * 4, 30), (x * 9, 28), (x * 10, 38), (x * 5, 42)], 38, 1.5)
    # dents : l'arcade s'éloigne de nous sur les côtés, donc les molaires se resserrent
    for i in range(-7, 8):
        x = 38 * np.sin(i * 0.165)
        w = 3.0 * np.cos(i * 0.165) + 0.25
        drop = 0.07 * i * i
        for top, sign in ((67 - drop, 1), (81.5 - drop, -1)):
            crown = [(x - w * .85, top), (x + w * .85, top), (x + w, top + sign * 6.5), (x - w, top + sign * 6.5)]
            root = [(x - w * .8, top), (x + w * .8, top), (x + w * .25, top - sign * 12), (x - w * .25, top - sign * 12)]
            s.poly(crown, 88, 72, 1.0, 1)
            s.poly(root, 32, 26, 1.0, 1)
    # suture coronale, à peine visible
    s.d += 0.06 * s.stroke(curve([(-54, -80), (-20, -68), (15, -70), (54, -80)]), 1.0)
    s.d = cv2.GaussianBlur(s.d, (0, 0), 1.3)
    return s.done(0.04)


# ---------------------------------------------------------------- tronc

def _vertebra(s, y, w, h, gain=1.0):
    """Corps (rectangle pincé), pédicules (deux yeux), apophyses."""
    g = gain
    s.poly([(-w, y - h), (0, y - h * .9), (w, y - h), (w * .86, y), (w, y + h), (0, y + h * .9), (-w, y + h), (-w * .86, y)],
           120 * g, 62 * g, 1.8, 2)
    for x in (-1, 1):
        s.shell(s.stroke([(x * w * .8, y - h * .2), (x * w * 1.75, y - h * .45)], h * .55), 62 * g, 45 * g, 1.4)
        a = np.linspace(0, 2 * np.pi, 14, endpoint=False)
        s.poly(np.c_[x * w * .58 + np.cos(a) * w * .2, y - h * .25 + np.sin(a) * h * .42], 70 * g, 15 * g, 1.1, 1)
    s.poly([(-2.6, y), (2.6, y), (3.4, y + h * 1.1), (-3.4, y + h * 1.1)], 60 * g, 50 * g, 1.2, 1)


def build_torso():
    """Origine : milieu des épaules. Épaules en (±180, 0), hanches en (±92, 500)."""
    s = Sprite(-215, -75, 215, 580, 1.8)
    # tissus mous : médiastin + cœur, puis abdomen (les poumons restent sombres)
    s.haze([(-26, -40), (26, -40), (34, 60), (74, 150), (78, 205), (-42, 205), (-34, 60)], 36, 11)
    s.haze([(-125, 215), (-60, 190), (60, 190), (125, 215), (128, 330), (120, 470), (-120, 470), (-128, 330)], 28, 18)

    # côtes : arc postérieur net, arc antérieur plus pâle
    half = [58, 88, 108, 120, 128, 133, 136, 137, 134, 126, 108, 78]
    for i, W in enumerate(half):
        y = -34 + i * 23.0
        for x in (-1, 1):
            back = curve([(x * 14, y), (x * W * .5, y - 7 + i * 1.2), (x * W * .88, y + 14 + i * 2.2), (x * W, y + 40 + i * 2.4)])
            if i >= 10:
                back = back[:40 if i == 10 else 28]
            s.shell(s.stroke(back, 9.5), 84, 40, 1.7)
            if i < 10:
                yf = y + 40 + i * 2.4
                # les côtes 7 à 10 remontent vers le sternum par du cartilage : on les raccourcit
                front = curve([(x * W, yf), (x * W * .93, yf + 18), (x * W * .74, yf + 32), (x * W * .5, yf + 40)])
                front = front[:60 if i < 6 else 60 - 9 * (i - 5)]
                s.shell(s.stroke(front, 10.5), 44, 22, 1.8)
    # sternum
    s.poly([(-27, -18), (27, -18), (17, 26), (15, 120), (6, 168), (-6, 168), (-15, 120), (-17, 26)], 30, 22, 3)
    # colonne : 12 thoraciques puis 5 lombaires
    for i in range(12):
        _vertebra(s, -34 + i * 23.0, 13 + i * .55, 9.2)
    for i in range(5):
        _vertebra(s, 247 + i * 33.0, 21 + i * 1.3, 13, 1.12)

    for x in (-1, 1):
        f = lambda p: [(x * a, b) for a, b in p]
        # omoplate, puis clavicule en S
        s.poly(f([(74, -8), (128, -24), (164, -22), (168, 14), (146, 34), (122, 92), (104, 142), (90, 118), (78, 40)]), 66, 20, 2.6)
        s.shell(s.stroke(curve(f([(60, -14), (110, -30), (150, -36), (176, -26)])), 9), 70, 45, 2)
        s.shell(s.stroke(curve(f([(14, -16), (56, -26), (104, -22), (158, -38)])), 12), 120, 62, 2.2)
        # aile iliaque
        s.poly(f([(34, 408), (64, 376), (112, 362), (143, 384), (140, 424), (122, 462), (116, 512), (84, 512), (62, 474), (40, 458)]),
               125, 46, 3.2)
        # cotyle (la cavité de la hanche)
        a = np.linspace(-2.6, .9, 30)
        s.shell(s.stroke(np.c_[x * (92 - 27 * np.cos(a)), 500 + 27 * np.sin(a)], 5), 95, 70, 1.6)
        # pubis + ischion autour du trou obturateur
        ring = smooth(f([(64, 490), (30, 520), (8, 526), (10, 548), (34, 566), (60, 572), (78, 552), (80, 516)]))
        s.shell(s.stroke(np.vstack([ring, ring[:1]]), 14), 98, 58, 2.4)
    # sacrum + coccyx
    s.poly([(-50, 404), (0, 398), (50, 404), (40, 446), (14, 490), (4, 516), (-4, 516), (-14, 490), (-40, 446)], 84, 56, 3)
    for i in range(4):
        for x in (-1, 1):
            s.carve([(x * (22 - 4 * i) + dx, 424 + 16 * i + dy) for dx, dy in ((-4, -3), (4, -3), (4, 3), (-4, 3))], .45, 1.2, 1)
    return s.done(0.06)


def build_neck_vertebra():
    s = Sprite(-34, -14, 34, 18, 5)
    _vertebra(s, 0, 11, 6.2, 1.1)
    return s.done()


# ---------------------------------------------------------------- petits os

def build_carpus():
    """8 os du carpe. Origine : poignet ; les métacarpes commencent vers y = 32."""
    s = Sprite(-34, -10, 34, 44, 7)
    blobs = [(-15, 5, 8, 7), (-2, 3, 8, 6.5), (10, 5, 6.5, 6), (15, 10, 4.5, 4.5),
             (-20, 20, 7, 6.5), (-10, 22, 6, 6.5), (2, 20, 7, 9.5), (14, 22, 7.5, 7.5)]
    for cx, cy, rx, ry in blobs:
        n = 9
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        r = 1 + RNG.uniform(-.12, .12, n)
        s.poly(np.c_[cx + np.cos(a) * rx * r * 1.12, cy + np.sin(a) * ry * r * 1.12], 135, 78, 1.3, 2)
    return s.done()


def build_foot():
    """Pied de profil. Origine : cheville ; talon vers x < 0, orteils vers x > 0."""
    s = Sprite(-75, -30, 185, 85, 3)
    s.poly([(-26, -8), (0, -20), (24, -10), (40, 8), (32, 24), (4, 22), (-22, 14)], 125, 66, 2.6)       # astragale
    s.poly([(-58, 24), (-46, 12), (-20, 16), (18, 26), (36, 36), (32, 52), (-10, 56), (-46, 68), (-62, 52)], 130, 66, 3)  # calcanéum
    s.poly([(36, 6), (50, 8), (54, 26), (42, 32), (34, 22)], 115, 66, 2)      # naviculaire
    s.poly([(34, 34), (54, 32), (60, 48), (40, 54)], 100, 58, 2)              # cuboïde
    s.poly([(52, 12), (74, 18), (78, 36), (56, 38)], 105, 60, 2)              # cunéiformes
    for i in range(4):                                                      # métatarses + orteils
        a, b = np.array([72 - i * 4, 24 + i * 8]), np.array([128 - i * 3, 52 + i * 5])
        s.shell(s.stroke([a, b], 9 - i), 88, 46, 1.6)
        c, e = b + (5, 2), b + (24 - i * 2, 6)
        s.shell(s.stroke([c, e], 8 - i), 88, 48, 1.5)
        s.shell(s.stroke([e + (5, 1), e + (15 - i, 2)], 6.5 - i * .7), 80, 48, 1.3)
    return s.done()


def build_atlas():
    atlas = build_long_bones()
    atlas.update(skull=build_skull(), torso=build_torso(), neck=build_neck_vertebra(),
                 carpus=build_carpus(), foot=build_foot())
    return atlas
