"""Étape 8c — Préparer la main 3D pour le navigateur.

Source : « Wrist Bones Full Hand_Human Skeleton », NIH 3D (3DPX-016815), par My Segmenter,
         https://3d.nih.gov/entries/3DPX-016815 — licence CC BY.

Le fichier contient deux mains (54 os) fusionnées en un seul maillage. On :
  1. soude les sommets en double puis sépare les os (morceaux connexes du maillage) ;
  2. garde une main et reconnaît chaque os d'après l'anatomie :
       - le carpe = les 8 os les plus proches du poignet,
       - chaque doigt = une chaîne d'os bout à bout, le pouce est la seule chaîne de 3 os ;
  3. calcule les articulations (le milieu entre deux os qui se suivent), qui correspondent
     aux 21 points de MediaPipe ;
  4. allège chaque os (regroupement des sommets sur une grille de 1,5 mm).

Sortie : web/assets/hand.bin (positions, normales, indices) + hand.json (os et articulations).
Lancer :  python -m web.prepare_hand
"""

import json
from pathlib import Path

import numpy as np

from web.prepare_skull import bake, read_glb

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "models" / "nih3d-hand-bones-3DPX-016815.glb"
OUT = Path(__file__).resolve().parent / "assets"
GRID_MM = 1.5

FINGERS = ["thumb", "index", "middle", "ring", "little"]
# Points MediaPipe au bout distal de chaque os de doigt (pouce : 3 os ; doigts : 4 os)
DISTAL = {"thumb": [2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12],
          "ring": [13, 14, 15, 16], "little": [17, 18, 19, 20]}
PHALANX = ["metacarpal", "proximal", "middle", "distal"]


def weld(P, I, decimals=2):
    """Fusionne les sommets identiques : le maillage d'origine les répète à chaque triangle."""
    q = np.round(P * 10**decimals).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return P[first], inv.ravel()[I.reshape(-1, 3)]


def components(T, n):
    """Numéro de morceau connexe pour chaque sommet (propagation du plus petit numéro)."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    lab = np.arange(n)
    while True:
        old = lab.copy()
        m = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
        np.minimum.at(lab, e[:, 0], m)
        np.minimum.at(lab, e[:, 1], m)
        lab = lab[lab][lab]  # saut de pointeur : converge bien plus vite
        if np.array_equal(lab, old):
            break
    return np.unique(lab, return_inverse=True)[1]


def bone_info(V):
    """Centre, axe principal (ACP) et extrémités d'un os."""
    c = V.mean(0)
    _, _, vt = np.linalg.svd(V - c, full_matrices=False)
    axis = vt[0]
    t = (V - c) @ axis
    lo, hi = np.percentile(t, 1), np.percentile(t, 99)
    return {"c": c, "axis": axis, "ends": (c + axis * lo, c + axis * hi), "len": hi - lo}


def decimate(V, T, grid):
    """Regroupe les sommets par cellule de grille (moyenne), supprime les triangles écrasés."""
    key = np.floor(V / grid).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    Vn = np.zeros((n, 3))
    np.add.at(Vn, inv, V)
    Vn /= np.bincount(inv, minlength=n)[:, None]
    Tn = inv[T]
    keep = (Tn[:, 0] != Tn[:, 1]) & (Tn[:, 1] != Tn[:, 2]) & (Tn[:, 0] != Tn[:, 2])
    used, Tn = np.unique(Tn[keep], return_inverse=True)
    return Vn[used], Tn.reshape(-1, 3)


def normals(V, T):
    """Normales lissées : somme des normales des triangles voisins (pondérées par l'aire)."""
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def identify(bones):
    """bones : liste d'infos pour UNE main (27 os). Renvoie les noms et les chaînes."""
    C = np.array([b["c"] for b in bones])
    hand_c = C.mean(0)
    _, _, vt = np.linalg.svd(C - hand_c)
    a = vt[0]
    # le carpe est l'amas le plus serré : on oriente l'axe du poignet vers le bout des doigts
    t = (C - hand_c) @ a
    if np.std(C[t < np.median(t)], 0).sum() > np.std(C[t >= np.median(t)], 0).sum():
        a, t = -a, -t
    elong = np.array([b["len"] for b in bones])
    order = np.argsort(t + 0.3 * elong)  # proche du poignet ET court = carpe
    carpals = set(order[:8].tolist())
    carp_c = C[list(carpals)].mean(0)

    # extrémités proximale / distale de chaque os (la plus proche du carpe = proximale)
    for i, b in enumerate(bones):
        e0, e1 = b["ends"]
        b["prox"], b["dist"] = (e0, e1) if np.linalg.norm(e0 - carp_c) < np.linalg.norm(e1 - carp_c) else (e1, e0)

    rest = [i for i in range(len(bones)) if i not in carpals]
    # parent d'un os = l'os dont l'extrémité distale est la plus proche de son extrémité proximale
    parent = {}
    for i in rest:
        best, bd = None, np.linalg.norm(bones[i]["prox"] - carp_c) * 0.55  # le carpe « gagne » s'il est proche
        for k in rest:
            if k == i:
                continue
            d = np.linalg.norm(bones[i]["prox"] - bones[k]["dist"])
            if d < bd and np.linalg.norm(bones[k]["c"] - carp_c) < np.linalg.norm(bones[i]["c"] - carp_c):
                best, bd = k, d
        parent[i] = best
    roots = [i for i in rest if parent[i] is None]
    chains = []
    for r in roots:
        ch = [r]
        while True:
            kids = [i for i in rest if parent[i] == ch[-1]]
            if not kids:
                break
            ch.append(min(kids, key=lambda i: np.linalg.norm(bones[i]["prox"] - bones[ch[-1]]["dist"])))
        chains.append(ch)
    lens = sorted(len(c) for c in chains)
    if lens != [3, 4, 4, 4, 4]:
        raise SystemExit(f"Chaînes de doigts inattendues : {lens}")

    # ordre des doigts : pouce (3 os), puis du plus proche au plus éloigné du pouce
    thumb = next(c for c in chains if len(c) == 3)
    others = [c for c in chains if c is not thumb]
    others.sort(key=lambda c: np.linalg.norm(bones[c[0]]["dist"] - bones[thumb[0]]["dist"]))
    return carpals, dict(zip(FINGERS, [thumb] + others)), a


def main():
    j, buf = read_glb(SRC)
    (_, P, _, I), = bake(j, buf)
    V, T = weld(P, I)
    lab = components(T, len(V))
    tl = lab[T[:, 0]]
    parts = []
    for k in range(tl.max() + 1):
        tk = T[tl == k]
        used, local = np.unique(tk, return_inverse=True)
        parts.append((V[used], local.reshape(-1, 3)))
    infos = [bone_info(v) for v, _ in parts]
    C = np.array([b["c"] for b in infos])
    # deux mains séparées sur x : on prend celle de droite dans le fichier
    side = C[:, 0] > np.median(C[:, 0])
    ids = np.where(side)[0]
    if len(ids) != 27:
        raise SystemExit(f"{len(ids)} os au lieu de 27")
    bones = [infos[i] for i in ids]
    carpals, fingers, _ = identify(bones)

    # Articulations (mm), indexées comme les 21 points de MediaPipe
    J = {}
    carp_pts = np.vstack([parts[ids[i]][0] for i in carpals])
    for f, ch in fingers.items():
        for n, (bi, lm) in enumerate(zip(ch, DISTAL[f])):
            b = bones[bi]
            nxt = bones[ch[n + 1]] if n + 1 < len(ch) else None
            J[lm] = (b["dist"] + nxt["prox"]) / 2 if nxt else b["dist"]
    J[1] = bones[fingers["thumb"][0]]["prox"]  # base du pouce (trapèze–métacarpien)
    # poignet : bord proximal du carpe, au milieu
    axis = J[9] - carp_pts.mean(0)
    axis /= np.linalg.norm(axis)
    tc = (carp_pts - carp_pts.mean(0)) @ axis
    J[0] = carp_pts.mean(0) + axis * np.percentile(tc, 4)

    # Os à exporter : nom, articulation de départ et d'arrivée
    out, meta = [], []
    for i in carpals:
        out.append(("carpal", i, None, None))
    for f, ch in fingers.items():
        lms = DISTAL[f]
        names = PHALANX if len(ch) == 4 else ["metacarpal", "proximal", "distal"]
        for n, bi in enumerate(ch):
            start = 1 if (f == "thumb" and n == 0) else (None if n == 0 else lms[n - 1])
            out.append((f"{f}_{names[n]}", bi, start, lms[n]))

    o = J[0].copy()
    pos, nor, idx = [], [], []
    vbase = ibase = 0
    tri = 0
    for name, bi, start, end in out:
        v, t = parts[ids[bi]]
        v, t = decimate(v, t, GRID_MM)
        n = normals(v, t)
        b = bones[bi]
        meta.append({"name": name, "start": start, "end": end,
                     "prox": (b["prox"] - o).round(3).tolist(),
                     "vertex": vbase, "vertices": len(v), "index": ibase, "indices": t.size})
        pos.append(v - o)
        nor.append(n)
        idx.append(t.ravel())
        vbase += len(v)
        ibase += t.size
        tri += len(t)
    pos = np.vstack(pos).astype(np.float32)
    nor = np.vstack(nor).astype(np.float32)
    idx = np.concatenate(idx).astype(np.uint32)
    (OUT / "hand.bin").write_bytes(pos.tobytes() + nor.tobytes() + idx.tobytes())
    joints = {str(k): (v - o).round(3).tolist() for k, v in sorted(J.items())}
    (OUT / "hand.json").write_text(json.dumps({
        "source": "NIH 3D 3DPX-016815, Wrist Bones Full Hand, My Segmenter, CC BY",
        "units": "mm", "origin": "poignet (point 0 de MediaPipe)",
        "vertices": len(pos), "indices": len(idx), "joints": joints, "bones": meta}, indent=1))
    size = (OUT / "hand.bin").stat().st_size
    print(f"hand.bin : {size / 1e6:.2f} Mo, {len(meta)} os, {tri} triangles (au lieu de {len(np.concatenate([parts[i][1] for i in ids]))})")
    L = lambda a, b: np.linalg.norm(J[a] - J[b])
    print("longueurs (mm) : poignet→majeur", round(L(0, 9)), "| index", [round(L(a, b)) for a, b in [(5, 6), (6, 7), (7, 8)]],
          "| pouce", [round(L(a, b)) for a, b in [(1, 2), (2, 3), (3, 4)]], "| largeur paume 5→17", round(L(5, 17)))


if __name__ == "__main__":
    main()
