"""Étape 2 — Détection de la main avec MediaPipe Hand Landmarker.

Sous le capot : deux CNN pré-entraînés par Google.
  1. un détecteur de paume (trouve la boîte de la main),
  2. un modèle de points de repère (prédit 21 points dans cette boîte).
On les utilise tels quels ; on ne les entraîne pas.

Numérotation des 21 points :
  0 = poignet
  pouce 1-4 · index 5-8 · majeur 9-12 · annulaire 13-16 · auriculaire 17-20
  (pour chaque doigt : base côté paume → bout du doigt)
"""

from pathlib import Path
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

# Les "os" : paires de points à relier (ce sera la base du rendu X-ray).
FINGERS = [
    (0, 1, 2, 3, 4),      # pouce
    (0, 5, 6, 7, 8),      # index
    (0, 9, 10, 11, 12),   # majeur
    (0, 13, 14, 15, 16),  # annulaire
    (0, 17, 18, 19, 20),  # auriculaire
]
BONES = [(f[i], f[i + 1]) for f in FINGERS for i in range(len(f) - 1)]
PALM = [(5, 9), (9, 13), (13, 17)]  # ligne des articulations


def ensure_model(path: Path = MODEL_PATH, url: str = MODEL_URL) -> Path:
    """Télécharge un modèle MediaPipe (moins de 10 Mo) la première fois."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Téléchargement du modèle MediaPipe…")
    # Le Python de python.org sur Mac n'a pas toujours les certificats SSL :
    # on utilise ceux du paquet certifi pour que le téléchargement marche partout.
    import ssl
    import certifi
    ctx = ssl.create_default_context(cafile=certifi.where())
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(url, context=ctx) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.replace(path)  # on ne garde le fichier que s'il est complet
    return path


class HandTracker:
    """Renvoie, pour chaque main, la liste de ses 21 points en pixels."""

    def __init__(self, num_hands: int = 2):
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.VIDEO,  # suit la main d'une image à l'autre
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()
        self._last_ts = -1

    def detect(self, frame_bgr):
        """frame BGR (OpenCV) → liste de mains, chaque main = 21 tuples (x, y, z)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # MediaPipe attend du RGB
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # En mode VIDEO, l'horodatage (ms) doit toujours augmenter.
        ts = int((time.perf_counter() - self._t0) * 1000)
        ts = max(ts, self._last_ts + 1)
        self._last_ts = ts

        result = self.landmarker.detect_for_video(image, ts)

        hands = []
        for landmarks in result.hand_landmarks:
            # x, y sont entre 0 et 1 → on les convertit en pixels ; z = profondeur relative.
            hands.append([(lm.x * w, lm.y * h, lm.z) for lm in landmarks])
        return hands

    def close(self):
        self.landmarker.close()


def draw_landmarks(frame, hand, color=(255, 255, 255)):
    """Dessin de contrôle : traits entre les points + numéros des 21 points."""
    pts = [(int(x), int(y)) for x, y, _ in hand]
    for a, b in BONES + PALM:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(frame, p, 4, (80, 200, 255), -1, cv2.LINE_AA)
        cv2.putText(frame, str(i), (p[0] + 6, p[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def crop_hand(frame, hand, size: int = 224, margin: float = 0.25):
    """Recadre la main dans un carré (avec marge) → image size×size, ou None.

    Utilisé à l'identique pour préparer le dataset ET à l'inférence :
    le CNN voit donc toujours des mains cadrées de la même façon.
    """
    h, w = frame.shape[:2]
    xs = [p[0] for p in hand]
    ys = [p[1] for p in hand]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    side = max(max(xs) - min(xs), max(ys) - min(ys)) * (1 + 2 * margin)
    if side < 16:
        return None
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    x1, y1 = int(cx + side / 2), int(cy + side / 2)
    # bord de l'image : on complète en noir plutôt que de déformer la main
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = frame[y0:y1, x0:x1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def detect_image(frame_bgr, num_hands: int = 1):
    """Détection sur une image fixe (mode IMAGE), pour préparer le dataset."""
    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=0.4,
    )
    if not hasattr(detect_image, "_lm"):
        detect_image._lm = vision.HandLandmarker.create_from_options(options)
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = detect_image._lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return [[(lm.x * w, lm.y * h, lm.z) for lm in lms] for lms in result.hand_landmarks]
