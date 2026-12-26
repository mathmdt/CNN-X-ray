"""Étape 8b — Préparer le crâne 3D pour le navigateur.

Source : « Skull and Eyes - Visible Human Male », NIH 3D (3DPX-020591),
         https://3d.nih.gov/entries/3DPX-020591 — licence CC BY.
         Segmenté à partir des images scanner du Visible Human Project (NLM).

Le fichier d'origine (7,7 Mo) contient des textures et des yeux, inutiles pour une
radio. On garde uniquement la géométrie des os, fusionnée en un seul maillage :
  - positions et normales, mises à l'échelle en centimètres,
  - repère du visage : x vers la droite du crâne, y vers le haut, z vers l'avant,
  - origine au milieu des deux yeux (nasion), comme les points de MediaPipe.
On calcule aussi quelques repères anatomiques pour caler le crâne sur ton visage.

Lancer :  python -m web.prepare_skull
"""

import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "models" / "nih3d-skull-visible-human-male.glb"
OUT = Path(__file__).resolve().parent / "assets"
FACE_HEIGHT_CM = 12.5  # avec ça, la longueur du crâne fait ~18,5 cm, comme un adulte moyen
KEEP_OUT = {"Eyes", "Eyes.001", "Eyes_Surface"}


def read_glb(path):
    b = path.read_bytes()
    jl = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + jl])
    off = 20 + jl
    bl = struct.unpack("<I", b[off:off + 4])[0]
    return j, b[off + 8:off + 8 + bl]


def accessor(j, buf, i):
    a = j["accessors"][i]
    v = j["bufferViews"][a["bufferView"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a["componentType"]]
    start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = v.get("byteStride", 0) or n * np.dtype(dt).itemsize
    raw = np.frombuffer(buf, np.uint8, count=stride * (a["count"] - 1) + n * np.dtype(dt).itemsize, offset=start)
    return np.lib.stride_tricks.as_strided(raw.view(dt), (a["count"], n), (stride, np.dtype(dt).itemsize)).copy()


def node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], np.float64).reshape(4, 4).T
    t = np.array(n.get("translation", [0, 0, 0]))
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    s = np.array(n.get("scale", [1, 1, 1]))
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def bake(j, buf):
    """Applique les transformations de chaque nœud et fusionne tous les os."""
    parts = []
    roots = j["scenes"][j.get("scene", 0)]["nodes"]

    def walk(i, parent):
        n = j["nodes"][i]
        if n.get("name") in KEEP_OUT:
            return
        m = parent @ node_matrix(n)
        if "mesh" in n:
            for p in j["meshes"][n["mesh"]]["primitives"]:
                pos = accessor(j, buf, p["attributes"]["POSITION"]).astype(np.float64)
                nor = accessor(j, buf, p["attributes"]["NORMAL"]).astype(np.float64)
                idx = accessor(j, buf, p["indices"]).ravel().astype(np.int64)
                pos = pos @ m[:3, :3].T + m[:3, 3]
                nor = nor @ np.linalg.inv(m[:3, :3])
                nor /= np.linalg.norm(nor, axis=1, keepdims=True) + 1e-12
                parts.append((n.get("name"), pos, nor, idx))
        for c in n.get("children", []):
            walk(c, m)

    for r in roots:
        walk(r, np.eye(4))
    return parts


def orient(parts):
    """Repère du fichier d'origine : y vers le haut, visage vers −x, z sur le côté.

    On le vérifie avec l'anatomie (mâchoire en bas, nez devant, occipital derrière),
    puis on passe au repère de MediaPipe : x à droite de l'image, y en haut, z vers la caméra.
    """
    get = lambda name: next(p for nm, p, _, _ in parts if nm == name).mean(0)
    assert get("Mandible")[1] < get("Frontal bone")[1], "la mâchoire devrait être en bas"
    assert get("Nasal bone")[0] < get("Occipital bone")[0], "le nez devrait être vers −x"
    return np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], np.float64)


def main():
    j, buf = read_glb(SRC)
    parts = bake(j, buf)
    R = orient(parts)
    pos = np.vstack([p for _, p, _, _ in parts]) @ R.T
    nor = np.vstack([n for _, _, n, _ in parts]) @ R.T
    idx, base, bones = [], 0, []
    for name, p, _, i in parts:
        idx.append(i + base)
        bones.append({"name": name, "start": int(sum(len(x) for x in idx[:-1])), "count": int(len(i))})
        base += len(p)
    idx = np.concatenate(idx)

    # Repères (cm). Nasion : point le plus en avant de la jonction front–nez.
    names = [nm for nm, _, _, _ in parts]
    sl = lambda name: slice(sum(len(parts[k][1]) for k in range(names.index(name))),
                            sum(len(parts[k][1]) for k in range(names.index(name) + 1)))
    nasal = pos[sl("Nasal bone")]
    # Axe de symétrie : le crâne est presque symétrique, son milieu en x sert de référence.
    xc = (pos[:, 0].min() + pos[:, 0].max()) / 2
    top = nasal[nasal[:, 1] > nasal[:, 1].max() - 0.4]
    nasion = top[top[:, 2].argmax()].copy()  # en haut du nez, le plus en avant
    nasion[0] = xc
    mand = pos[sl("Mandible")]
    chin = mand[np.abs(mand[:, 0] - xc) < 1.0]         # bande centrale de la mandibule
    menton = chin[chin[:, 1].argmin()].copy()            # le point le plus bas du menton
    menton[0] = xc
    # Zygions : les points les plus écartés des pommettes (largeur du visage)
    zyg = pos[sl("Zygomatic bone")]
    half = (zyg[:, 0].max() - zyg[:, 0].min()) / 2
    zc = zyg[np.abs(np.abs(zyg[:, 0] - xc) - half) < 1.5].mean(0)  # hauteur et profondeur des pommettes
    zyg_r, zyg_l = np.array([xc + half, zc[1], zc[2]]), np.array([xc - half, zc[1], zc[2]])
    # Base du crâne : le bord arrière du trou occipital, là où commence le cou
    occ = pos[sl("Occipital bone")]
    mid = occ[np.abs(occ[:, 0] - xc) < 1.0]
    base = mid[mid[:, 1].argmin()] + np.array([0, 0, 2.0])
    base[0] = xc
    # Le fichier n'est pas en centimètres : on le met à l'échelle d'un adulte moyen,
    # hauteur du visage osseux (nasion → menton) ≈ 12,5 cm.
    k = FACE_HEIGHT_CM / np.linalg.norm(menton - nasion)
    pos = (pos - nasion) * k
    rel = lambda v: ((v - nasion) * k).round(3).tolist()
    lm = {"nasion": [0.0, 0.0, 0.0], "menton": rel(menton), "zygionR": rel(zyg_r), "zygionL": rel(zyg_l),
          "base": rel(base),
          "min": pos.min(0).round(3).tolist(), "max": pos.max(0).round(3).tolist()}

    # GLB minimal : un maillage, positions + normales + indices
    P, N = pos.astype(np.float32).tobytes(), nor.astype(np.float32).tobytes()
    I = idx.astype(np.uint32).tobytes()
    bin_ = P + N + I
    gltf = {
        "asset": {"version": "2.0", "generator": "CNN-X-ray web/prepare_skull.py",
                  "copyright": "NIH 3D 3DPX-020591, Visible Human Male skull, CC BY"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "skull", "mesh": 0}],
        "meshes": [{"name": "skull", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
        "buffers": [{"byteLength": len(bin_)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(P), "target": 34962},
                        {"buffer": 0, "byteOffset": len(P), "byteLength": len(N), "target": 34962},
                        {"buffer": 0, "byteOffset": len(P) + len(N), "byteLength": len(I), "target": 34963}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(nor), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": len(idx), "type": "SCALAR"}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    bin_ += b"\0" * (-len(bin_) % 4)
    glb = (struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(bin_))
           + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(bin_), b"BIN\0") + bin_)
    (OUT / "skull.glb").write_bytes(glb)
    (OUT / "skull.json").write_text(json.dumps({**lm, "bones": bones}, indent=1))
    print(f"skull.glb : {len(glb) / 1e6:.2f} Mo, {len(pos)} sommets, {len(idx) // 3} triangles")
    print(f"échelle ×{k:.3f} · taille (cm) :", (pos.max(0) - pos.min(0)).round(1), "· menton :", lm["menton"])


if __name__ == "__main__":
    main()
