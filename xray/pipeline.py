"""Le moteur commun : une image entre, la même image avec l'effet X-ray ressort.

`app.py` (fenêtre OpenCV) et `app_gradio.py` (navigateur) utilisent tous deux
cette classe : une amélioration ici profite aux deux.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import threading

from xray.body import BodyTracker
from xray.frame_zone import XrayZone
from xray.hands import HandTracker, draw_landmarks
from xray.render import PALETTES, XrayRenderer

try:
    from gestures.predict import GestureClassifier
except ImportError:  # torch/timm pas encore installés
    GestureClassifier = None

PALETTE_NAMES = list(PALETTES)


@lru_cache(maxsize=1)
def get_renderer() -> XrayRenderer:
    """L'atlas d'os prend ~2 s à dessiner : on le crée une fois et on le partage."""
    return XrayRenderer()


class XrayPipeline:
    """État complet d'UNE vidéo : suivi des mains et du corps, geste, palette, cadre."""

    def __init__(self):
        self.renderer = get_renderer()
        self.hands_tracker = HandTracker(num_hands=2)
        self.body_tracker = BodyTracker()
        self.classifier = None
        if GestureClassifier and GestureClassifier.available():
            self.classifier = GestureClassifier()
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()  # une seule image à la fois
        self._closed = False
        self.zone = None               # créé à la première image, à sa taille
        self.full = False
        self.palette = PALETTE_NAMES[0]
        self.xray_on = True
        self.use_gestures = True
        self.show_points = False
        self.gesture, self.conf = None, 0.0

    def next_palette(self):
        i = PALETTE_NAMES.index(self.palette)
        self.palette = PALETTE_NAMES[(i + 1) % len(PALETTE_NAMES)]

    def _react(self, frame, hands):
        """Lit le geste avec le CNN et réagit quand il CHANGE."""
        if not (self.classifier and self.use_gestures):
            self.gesture, self.conf = None, 0.0
            return
        previous = self.gesture
        self.gesture, self.conf = self.classifier.update(frame, hands)
        if self.gesture != previous:
            if self.gesture == "peace":
                self.next_palette()
            elif self.gesture == "fist":
                self.xray_on = False
            elif self.gesture == "palm":
                self.xray_on = True

    def process(self, frame):
        """Applique l'effet sur `frame` (BGR, déjà en miroir), modifiée sur place."""
        with self._lock:
            if self._closed:
                return frame
            h, w = frame.shape[:2]
            if self.zone is None or self.zone.size != (w, h):
                self.zone = XrayZone(w, h)
            if self.zone.full != self.full:
                self.zone.toggle_full()

            # Main et corps sont détectés EN MÊME TEMPS, chacun dans son thread :
            # on attend le plus lent des deux au lieu de la somme.
            body_job = self._pool.submit(self.body_tracker.detect, frame)
            hands = self.hands_tracker.detect(frame)
            body = body_job.result()

            alpha = self.zone.update(hands, body)
            self._react(frame, hands)
            if self.xray_on:
                self.renderer.apply(frame, hands, body, self.zone.rect, alpha, self.palette)
            self.zone.draw(frame)
            if self.show_points:
                for hand in hands:
                    draw_landmarks(frame, hand)
            return frame

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._pool.shutdown()
            self.hands_tracker.close()
            self.body_tracker.close()
