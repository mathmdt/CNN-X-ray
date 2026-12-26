"""Étape 8a — Exporter vers le navigateur ce que Python a fabriqué.

  1. L'atlas d'os   → une image PNG par os + atlas.json (position en mm, longueurs, palettes)
  2. Le CNN gestes  → gestures.onnx

ONNX est un format d'échange : il décrit le réseau (couches + poids) sans dépendre de
PyTorch. Le navigateur l'exécute ensuite avec onnxruntime-web.

Lancer (depuis ~/CNN-X-ray) :  python -m web.export_assets
"""

import json
from pathlib import Path

import cv2
import numpy as np

from xray.render import DEFAULT_HAND, LENGTHS, PALETTES, get_atlas

OUT = Path(__file__).resolve().parent / "assets"
VAL = Path(__file__).resolve().parent.parent / "data" / "crops" / "val"


def export_atlas():
    sprites = {}
    for name, s in get_atlas().items():
        img = s.mips[0][0]
        cv2.imwrite(str(OUT / f"{name}.png"), img)
        h, w = img.shape
        sprites[name] = {"x0": s.x0, "y0": s.y0, "x1": s.x0 + w / s.res, "y1": s.y0 + h / s.res}
    meta = {"sprites": sprites, "lengths": LENGTHS, "palettes": PALETTES,
            "defaultHand": DEFAULT_HAND.round(4).tolist()}
    (OUT / "atlas.json").write_text(json.dumps(meta, default=float))
    print(f"{len(sprites)} os exportés")


def export_cnn():
    import onnxruntime as ort
    import torch
    from gestures.predict import GestureClassifier

    clf = GestureClassifier()
    path = OUT / "gestures.onnx"
    torch.onnx.export(clf.model, (torch.zeros(1, 3, 224, 224),), str(path),
                      input_names=["image"], output_names=["logits"],
                      dynamo=True, external_data=False)  # un seul fichier, poids inclus
    (OUT / "gestures.json").write_text(json.dumps(clf.classes))

    # Vérification : ONNX doit donner les mêmes réponses que PyTorch
    sess = ort.InferenceSession(str(path))
    same = good = n = 0
    gap = 0.0
    for c in clf.classes:
        for f in sorted((VAL / c).glob("*.jpg")):
            x = clf._prepare(cv2.imread(str(f)))
            with torch.no_grad():
                a = clf.model(x)[0].numpy()
            b = sess.run(None, {"image": x.numpy()})[0][0]
            n, same = n + 1, same + (a.argmax() == b.argmax())
            good += clf.classes[b.argmax()] == c
            gap = max(gap, float(np.abs(a - b).max()))
    print(f"CNN exporté ({path.stat().st_size / 1e6:.1f} Mo)", end="")
    if n:
        print(f" : {same}/{n} réponses identiques à PyTorch, précision {good / n:.1%}, écart max {gap:.1e}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    export_atlas()
    export_cnn()
