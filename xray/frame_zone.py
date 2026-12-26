"""Étape 3 — Le cadre X-ray.

Un rectangle fixe à l'écran. Quand le centre de la paume (point 9)
entre dedans, l'effet X-ray s'allume en fondu ; quand il sort, il s'éteint.
"""

import time

import cv2


class XrayZone:
    def __init__(self, width: int, height: int, ratio_w: float = 0.4, ratio_h: float = 0.7,
                 fade_s: float = 0.18, hold_frames: int = 4):
        w, h = int(width * ratio_w), int(height * ratio_h)
        self.x0 = (width - w) // 2
        self.y0 = (height - h) // 2
        self.x1, self.y1 = self.x0 + w, self.y0 + h
        self.fade_s = fade_s            # durée du fondu (secondes)
        self.hold_frames = hold_frames  # hystérésis : nb de frames avant de changer d'état
        self.active = False
        self.alpha = 0.0                # 0 = image normale, 1 = X-ray complet
        self._streak = 0
        self._last = time.perf_counter()

    @property
    def rect(self):
        return self.x0, self.y0, self.x1, self.y1

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def update(self, hands) -> float:
        """Met à jour l'état à partir des mains détectées ; renvoie alpha (0 à 1)."""
        inside = any(self.contains(h[9][0], h[9][1]) for h in hands)

        # Hystérésis : il faut `hold_frames` frames d'affilée pour changer d'état,
        # sinon l'effet clignote quand la main frôle le bord.
        if inside != self.active:
            self._streak += 1
            if self._streak >= self.hold_frames:
                self.active, self._streak = inside, 0
        else:
            self._streak = 0

        # Fondu : alpha avance vers 1 (ou 0) en `fade_s` secondes.
        now = time.perf_counter()
        step = (now - self._last) / self.fade_s
        self._last = now
        target = 1.0 if self.active else 0.0
        if self.alpha < target:
            self.alpha = min(target, self.alpha + step)
        else:
            self.alpha = max(target, self.alpha - step)
        return self.alpha

    def draw(self, frame, color=(230, 230, 230)):
        """Cadre façon viseur : coins seulement, plus un fin contour."""
        x0, y0, x1, y1 = self.rect
        c = int(min(x1 - x0, y1 - y0) * 0.12)  # longueur des coins
        cv2.rectangle(frame, (x0, y0), (x1, y1), (110, 110, 110), 1, cv2.LINE_AA)
        for (px, py, dx, dy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
            cv2.line(frame, (px, py), (px + dx * c, py), color, 3, cv2.LINE_AA)
            cv2.line(frame, (px, py), (px, py + dy * c), color, 3, cv2.LINE_AA)
