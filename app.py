"""CNN-X-ray — boucle principale.

Étape 1 : webcam en miroir (OpenCV) + compteur FPS
Étape 2 : MediaPipe détecte la main (21 points)
Étape 3 : cadre X-ray, l'effet s'allume quand la paume entre dedans
Étape 4 : rendu du squelette façon radiographie
Étape 5 : ton CNN de gestes (si models/gestures.pt existe)
    ✌️ peace = palette suivante · ✊ fist = coupe l'effet · 🖐 palm = effet normal

Lancer :  python app.py              (caméra 0)
          python app.py --camera 1   (autre caméra, ex. la webcam du Mac si 0 = iPhone)
          python app.py --list       (liste les caméras disponibles)
Touches : q = quitter · d = afficher/masquer les 21 points (debug)
"""

import argparse
import time

import cv2

from xray.capture import Camera, list_cameras
from xray.frame_zone import XrayZone
from xray.hands import HandTracker, draw_landmarks
from xray.render import PALETTES, apply_xray

try:
    from gestures.predict import GestureClassifier
except ImportError:  # torch/timm pas encore installés
    GestureClassifier = None

WINDOW = "CNN-X-ray"
TEXT_COLOR = (230, 230, 230)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="numéro de la caméra")
    ap.add_argument("--list", action="store_true", help="lister les caméras et quitter")
    args = ap.parse_args()
    if args.list:
        for i, (w, h) in list_cameras():
            print(f"caméra {i} : {w}×{h}")
        return

    cam = Camera(index=args.camera, width=1280, height=720)
    print(f"Caméra {args.camera} ouverte en {cam.width}×{cam.height}. q = quitter, d = points debug.")

    tracker = HandTracker(num_hands=2)
    zone = XrayZone(cam.width, cam.height)
    show_points = False

    classifier = None
    if GestureClassifier and GestureClassifier.available():
        classifier = GestureClassifier()
        print(f"CNN de gestes chargé : {classifier.classes}")
    palettes = list(PALETTES)
    palette_i, last_gesture, xray_on = 0, None, True
    fps, last = 0.0, time.perf_counter()

    try:
        while True:
            frame = cam.read()
            if frame is None:
                print("Plus d'image reçue de la caméra.")
                break

            hands = tracker.detect(frame)               # étape 2
            alpha = zone.update(hands)                  # étape 3

            gesture = None
            if classifier:                              # étape 5
                gesture, conf = classifier.update(frame, hands)
                if gesture != last_gesture:             # on réagit au CHANGEMENT de geste
                    if gesture == "peace":
                        palette_i = (palette_i + 1) % len(palettes)
                    elif gesture == "fist":
                        xray_on = False
                    elif gesture == "palm":
                        xray_on = True
                    last_gesture = gesture

            if xray_on:                                 # étape 4
                apply_xray(frame, hands, zone.rect, alpha, palettes[palette_i])
            zone.draw(frame)

            if show_points:
                for hand in hands:
                    draw_landmarks(frame, hand)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            cv2.putText(frame, f"{fps:4.1f} FPS", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, TEXT_COLOR, 2, cv2.LINE_AA)
            if gesture:
                cv2.putText(frame, f"{gesture} {conf:.0%}", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT_COLOR, 2, cv2.LINE_AA)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d"):
                show_points = not show_points
    finally:
        tracker.close()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
