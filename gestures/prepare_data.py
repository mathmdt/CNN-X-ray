"""Étape 5a — Préparer le dataset de gestes à partir de HaGRID (Hugging Face).

1. Télécharge un sous-ensemble de HaGRID depuis le Hub
   (dataset schwein69/hagrid-subset : images plein cadre, rangées par geste).
2. Passe chaque image dans MediaPipe et choisit la main qui fait le geste
   (la personne a souvent une 2e main, pendante : cf. choose_hand).
3. Recadre la main en 224×224 avec la MÊME fonction que l'appli (crop_hand).
4. Range les crops dans data/crops/{train,val}/{geste}/.

Lancer (depuis ~/CNN-X-ray, venv activé) :
    python -m gestures.prepare_data --per-class 300
Refaire tous les crops (après un changement de ce script) :
    python -m gestures.prepare_data --per-class 300 --redo
"""

import argparse
import random
from pathlib import Path

import cv2
from huggingface_hub import HfApi, hf_hub_download

from xray.hands import crop_hand, detect_image

REPO = "schwein69/hagrid-subset"
# Les gestes retenus pour piloter les effets (tu peux en changer).
CLASSES = ["palm", "fist", "peace", "like", "no_gesture"]
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "crops"


def points_down(hand) -> bool:
    """Vrai si la main pend : le vecteur poignet (0) → base du majeur (9) va vers le bas.

    En image, y augmente vers le BAS. On exige dy > |dx| (à moins de 45° de la
    verticale) pour ne pas rejeter un pouce levé, où la paume est à l'horizontale.
    """
    dx, dy = hand[9][0] - hand[0][0], hand[9][1] - hand[0][1]
    return dy > abs(dx)


def choose_hand(hands, cls):
    """Choisit la main qui fait le geste, ou None si aucune ne convient.

    Sans ce tri, une main pendante est étiquetée « peace » ou « palm » :
    c'est du bruit d'étiquettes, et le CNN apprend des exemples faux.
    """
    if not hands:
        return None
    if cls == "no_gesture":
        return hands[0]  # ici, une main pendante est un bon exemple
    raised = [h for h in hands if not points_down(h)]
    # la main la plus haute = le plus petit y au centre de la paume (point 9)
    return min(raised, key=lambda h: h[9][1], default=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=300, help="images d'entraînement par geste")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--redo", action="store_true",
                    help="supprime les anciens crops et les recalcule")
    args = ap.parse_args()

    api = HfApi()
    all_files = api.list_repo_files(REPO, repo_type="dataset")
    random.seed(0)

    for cls in CLASSES:
        for split, n in [("train", args.per_class), ("val", int(args.per_class * args.val_ratio))]:
            prefix = f"data/{split}/{cls}/"
            files = sorted(f for f in all_files if f.startswith(prefix))
            random.shuffle(files)
            files = files[:n]
            out_dir = OUT / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            if args.redo:  # sinon les anciens crops, mal choisis, resteraient en place
                for old in out_dir.glob("*.jpg"):
                    old.unlink()
            kept = 0
            for i, f in enumerate(files, 1):
                dest = out_dir / Path(f).name
                if dest.exists():
                    kept += 1
                    continue
                path = hf_hub_download(REPO, f, repo_type="dataset")  # mis en cache par HF
                img = cv2.imread(path)
                if img is None:
                    continue
                # les images HaGRID sont grandes : on réduit avant la détection
                scale = 960 / max(img.shape[:2])
                if scale < 1:
                    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                hand = choose_hand(detect_image(img, num_hands=2), cls)
                if hand is None:
                    continue  # aucune main trouvée, ou seulement une main pendante
                crop = crop_hand(img, hand)
                if crop is not None:
                    cv2.imwrite(str(dest), crop)
                    kept += 1
                if i % 50 == 0:
                    print(f"  {split}/{cls} : {i}/{len(files)}")
            print(f"{split}/{cls} : {kept} crops gardés sur {len(files)} images")

    print(f"\nDataset prêt dans {OUT}")


if __name__ == "__main__":
    main()
