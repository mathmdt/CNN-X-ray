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

import cv2

from xray.capture import Camera, list_cameras
from xray.pipeline import XrayPipeline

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

    pipe = XrayPipeline()  # étapes 2 à 6 : voir xray/pipeline.py
    if pipe.classifier:
        print(f"CNN de gestes chargé : {pipe.classifier.classes}")
    fps, last = 0.0, time.perf_counter()

    try:
        while True:
            frame = cam.read()
            if frame is None:
                print("Plus d'image reçue de la caméra.")
                break

            pipe.process(frame)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            if pipe.show_points:
                text = f"{fps:4.1f} FPS" + (f"   {pipe.gesture} {pipe.conf:.0%}" if pipe.gesture else "")
                cv2.putText(frame, text, (20, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 1, cv2.LINE_AA)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                pipe.full = not pipe.full
            if key == ord("p"):
                pipe.next_palette()
            if key == ord("d"):
                pipe.show_points = not pipe.show_points
    finally:
        pipe.close()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
