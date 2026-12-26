"""Étape 6a — Détection du corps avec MediaPipe Pose Landmarker.

Comme pour la main, c'est un CNN pré-entraîné par Google, utilisé tel quel.
Il donne deux choses pour la personne à l'image :
  1. 33 points (articulations + visage), chacun avec une `visibilité` de 0 à 1,
  2. un masque de segmentation : pour chaque pixel, « est-ce la personne ? ».
Les points placent les os ; le masque donne la silhouette de la chair.

Points utilisés :
  0 nez · 2/5 yeux · 7/8 oreilles · 9/10 bouche
  11/12 épaules · 13/14 coudes · 15/16 poignets · 17/18 auriculaires · 19/20 index
  23/24 hanches · 25/26 genoux · 27/28 chevilles · 29/30 talons · 31/32 pointes des pieds
"""

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from xray.hands import ensure_model

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"


@dataclass
class Body:
    points: np.ndarray      # (33, 2) en pixels
    visibility: np.ndarray  # (33,) de 0 à 1
    mask: np.ndarray        # silhouette, uint8 0–255, même taille que la frame


class BodyTracker:
    """Renvoie un `Body` pour la personne à l'image, ou None."""

    def __init__(self, video: bool = True):
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        options = vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(
                model_asset_path=str(ensure_model(MODEL_PATH, MODEL_URL))),
            running_mode=mode,
            num_poses=1,
            output_segmentation_masks=True,
        )
        self.video = video
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()
        self._last_ts = -1

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        # Le CNN travaille de toute façon en 256×256 : lui donner une image réduite
        # ne change presque rien aux points et accélère le calcul du masque.
        k = min(1.0, 640 / max(h, w))
        small = cv2.resize(frame_bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            ts = max(int((time.perf_counter() - self._t0) * 1000), self._last_ts + 1)
            self._last_ts = ts
            result = self.landmarker.detect_for_video(image, ts)
        else:
            result = self.landmarker.detect(image)
        if not result.pose_landmarks:
            return None
        lms = result.pose_landmarks[0]
        mask = np.squeeze(result.segmentation_masks[0].numpy_view())
        return Body(
            points=np.array([(lm.x * w, lm.y * h) for lm in lms], np.float32),
            visibility=np.array([lm.visibility for lm in lms], np.float32),
            mask=cv2.resize(cv2.convertScaleAbs(mask, alpha=255), (w, h)),
        )

    def close(self):
        self.landmarker.close()
