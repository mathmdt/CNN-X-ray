"""Étape 5c — Utiliser ton CNN de gestes en direct.

Le CNN ne tourne qu'une frame sur `every` pour garder le temps réel,
et on lisse la décision sur les dernières prédictions (vote majoritaire).
"""

import json
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import timm
import torch

from xray.hands import crop_hand

MODELS = Path(__file__).resolve().parent.parent / "models"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class GestureClassifier:
    def __init__(self, every: int = 4, min_conf: float = 0.6, history: int = 5):
        meta = json.loads((MODELS / "gestures.json").read_text())
        self.classes = meta["classes"]
        self.model = timm.create_model(meta["model"], pretrained=False, num_classes=len(self.classes))
        self.model.load_state_dict(torch.load(MODELS / "gestures.pt", map_location="cpu"))
        self.model.eval()
        self.every, self.min_conf = every, min_conf
        self.votes = deque(maxlen=history)
        self.frame_i = 0
        self.label, self.conf = None, 0.0

    @staticmethod
    def available() -> bool:
        return (MODELS / "gestures.pt").exists() and (MODELS / "gestures.json").exists()

    def _prepare(self, crop_bgr):
        # mêmes étapes que transforms.ToTensor + Normalize à l'entraînement
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = (rgb - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)

    def update(self, frame, hands):
        """Renvoie (geste, confiance) ; recalcule une frame sur `every`."""
        self.frame_i += 1
        if not hands:
            self.votes.clear()
            self.label, self.conf = None, 0.0
            return self.label, self.conf
        if self.frame_i % self.every:
            return self.label, self.conf

        crop = crop_hand(frame, hands[0])
        if crop is None:
            return self.label, self.conf
        with torch.no_grad():
            probs = torch.softmax(self.model(self._prepare(crop)), dim=1)[0]
        conf, idx = probs.max(0)
        if conf.item() >= self.min_conf:
            self.votes.append(self.classes[idx.item()])
        if self.votes:
            self.label = Counter(self.votes).most_common(1)[0][0]
            self.conf = conf.item()
        return self.label, self.conf
