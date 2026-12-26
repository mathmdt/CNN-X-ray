"""Étape 3 — Le cadre X-ray.

Un rectangle fixe à l'écran. Quand une main (centre de la paume, point 9) ou le
corps (nez ou épaules) entre dedans, l'effet s'allume en fondu ; quand plus rien
n'est dedans, il s'éteint. `toggle_full` agrandit le cadre à toute l'image.
"""

import time

import cv2


class XrayZone:
    def __init__(self, width: int, height: int, ratio_w: float = 0.5, ratio_h: float = 0.86,
                 fade_s: float = 0.18, hold_frames: int = 4):
        self.size, self.ratios = (width, height), (ratio_w, ratio_h)
        self.full = False
        self._place(ratio_w, ratio_h)
        self.fade_s = fade_s            # durée du fondu (secondes)
        self.hold_frames = hold_frames  # hystérésis : nb de frames avant de changer d'état
        self.active = False
        self.alpha = 0.0                # 0 = image normale, 1 = X-ray complet
        self._streak = 0
        self._last = time.perf_counter()

    def _place(self, ratio_w, ratio_h):
        width, height = self.size
        w, h = int(width * ratio_w), int(height * ratio_h)
        self.x0, self.y0 = (width - w) // 2, (height - h) // 2
        self.x1, self.y1 = self.x0 + w, self.y0 + h

    def toggle_full(self):
        self.full = not self.full
        self._place(*((1.0, 1.0) if self.full else self.ratios))

    @property
    def rect(self):
        return self.x0, self.y0, self.x1, self.y1

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def update(self, hands, body=None) -> float:
        """Met à jour l'état à partir des mains et du corps ; renvoie alpha (0 à 1)."""
        inside = any(self.contains(h[9][0], h[9][1]) for h in hands)
        if body is not None:
            inside = inside or any(body.visibility[i] > 0.5 and self.contains(*body.points[i])
                                   for i in (0, 11, 12))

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

    def draw(self, frame, color=(255, 250, 244)):
        """Fin liseré blanc et coins marqués, comme le bord d'un film radio."""
        if self.full:
            return
        x0, y0, x1, y1 = self.rect
        c = int(min(x1 - x0, y1 - y0) * 0.06)  # longueur des coins
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
        for (px, py, dx, dy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
            cv2.line(frame, (px, py), (px + dx * c, py), color, 3, cv2.LINE_AA)
            cv2.line(frame, (px, py), (px, py + dy * c), color, 3, cv2.LINE_AA)
