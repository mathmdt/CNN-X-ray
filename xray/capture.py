"""Étape 1 — Capture webcam avec OpenCV.

OpenCV ne reconnaît rien : il ouvre la caméra et livre les images
(frames) une par une, sous forme de tableaux NumPy (hauteur, largeur, 3)
en BGR, valeurs 0–255.
"""

import cv2


class Camera:
    """Ouvre la webcam et renvoie des frames en miroir (effet selfie)."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Impossible d'ouvrir la caméra {index}. "
                "Vérifie qu'aucune autre appli ne l'utilise, "
                "et autorise l'accès caméra au terminal (macOS : Réglages > Confidentialité)."
            )
        # On *demande* une résolution ; la caméra peut en choisir une autre.
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self):
        """Renvoie la frame suivante en BGR, retournée en miroir, ou None."""
        ok, frame = self.cap.read()
        if not ok:
            return None
        return cv2.flip(frame, 1)  # 1 = miroir horizontal

    @staticmethod
    def to_rgb(frame):
        """MediaPipe attend du RGB ; OpenCV fournit du BGR."""
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def release(self):
        self.cap.release()


def list_cameras(max_index: int = 5):
    """Teste les caméras 0 à max_index-1 ; renvoie [(numéro, (largeur, hauteur))].

    Sur Mac, OpenCV ne donne pas leur nom. Avec Continuity Camera, l'iPhone
    prend souvent le numéro 0 et la webcam intégrée le 1 (ou l'inverse).
    """
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok:
                found.append((i, (frame.shape[1], frame.shape[0])))
        cap.release()
    return found
