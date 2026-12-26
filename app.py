"""CNN-X-ray — boucle principale.

Étape 1 : webcam en miroir (OpenCV) + compteur FPS
Étape 2 : MediaPipe détecte la main (21 points)
Étape 3 : cadre X-ray, l'effet s'allume quand la paume entre dedans
Étape 4 : rendu du squelette façon radiographie bleue
Étape 5 : ton CNN de gestes (si models/gestures.pt existe)
    ✌️ peace = palette suivante · ✊ fist = coupe l'effet · 🖐 palm = effet normal
Étape 6 : squelette du corps entier (MediaPipe Pose)

Lancer :  python app.py              (caméra 0)
          python app.py --camera 1   (autre caméra, ex. la webcam du Mac si 0 = iPhone)
          python app.py --list       (liste les caméras disponibles)
Touches : q = quitter · f = cadre / plein écran · p = palette suivante
          d = afficher/masquer les points de la main et les FPS (debug)
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2

from xray.body import BodyTracker
from xray.capture import Camera, list_cameras
from xray.frame_zone import XrayZone
from xray.hands import HandTracker, draw_landmarks
from xray.render import PALETTES, XrayRenderer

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
    print(f"Caméra {args.camera} ouverte en {cam.width}×{cam.height}. q = quitter, f = plein écran, p = palette, d = debug.")

    tracker = HandTracker(num_hands=2)
    body_tracker = BodyTracker()
    renderer = XrayRenderer()
    # Main et corps sont détectés EN MÊME TEMPS, chacun dans son thread :
    # on attend le plus lent des deux au lieu de la somme.
    pool = ThreadPoolExecutor(max_workers=2)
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

            body_job = pool.submit(body_tracker.detect, frame)  # étape 6
            hands = tracker.detect(frame)               # étape 2
            body = body_job.result()
            alpha = zone.update(hands, body)            # étape 3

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
                renderer.apply(frame, hands, body, zone.rect, alpha, palettes[palette_i])
            zone.draw(frame)

            if show_points:
                for hand in hands:
                    draw_landmarks(frame, hand)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            if show_points:
                text = f"{fps:4.1f} FPS" + (f"   {gesture} {conf:.0%}" if gesture else "")
                cv2.putText(frame, text, (20, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 1, cv2.LINE_AA)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                zone.toggle_full()
            if key == ord("p"):
                palette_i = (palette_i + 1) % len(palettes)
            if key == ord("d"):
                show_points = not show_points
    finally:
        pool.shutdown()
        tracker.close()
        body_tracker.close()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
