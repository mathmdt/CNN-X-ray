# CNN-X-ray

Projet d'apprentissage CNN de Mathilde (niveau intermédiaire en deep learning). Réponds et commente le code en français, et explique les concepts au fil de l'eau.

## But
Webcam en direct : un cadre est dessiné à l'écran ; quand la main y passe, elle s'affiche en radiographie (fond sombre, os blancs lumineux). Inspiré d'un reel d'elivtley.

## Pipeline (par frame, cible 30 FPS sur CPU, Mac M-series)
1. `xray/capture.py` — OpenCV : webcam, miroir, BGR → RGB. FAIT.
2. `xray/hands.py` — MediaPipe Hand Landmarker : 21 points. FAIT (lissage One Euro Filter à ajouter).
3. `xray/frame_zone.py` — cadre X-ray, test d'entrée (centre de paume, point 9), hystérésis, fondu. FAIT.
4. `xray/render.py` — fond radio, chair translucide, os (phalanges, métacarpes, carpe), lueur. FAIT (v1, réglages à affiner devant la webcam).
5. `gestures/` — CNN de gestes perso : HaGRID (Hugging Face datasets) + timm (MobileNetV3/ResNet-18), fine-tuning, inférence une frame sur 4. CODÉ (prepare_data.py, train.py, predict.py) ; à lancer : préparation des données puis entraînement. Gestes : peace = palette suivante, fist = coupe l effet, palm = effet normal.
6. `app_gradio.py` — interface Gradio, publication sur un Space Hugging Face.

## Conventions
- Lancer : `python app.py` (option `--camera N` ; `--list` pour lister ; sur ce Mac la caméra 0 peut être l iPhone via Continuity Camera), quitter avec `q`.
- Venv local `.venv`, dépendances dans `requirements.txt`.
- Repo GitHub : github.com/mathmdt/CNN-X-ray (privé).
- Avancer étape par étape ; Mathilde teste chaque étape à la webcam avant la suivante.

## Git
- Commits et PR au nom de Mathilde uniquement : aucune ligne "Co-Authored-By: Claude", aucune mention de Claude ou de Claude Code dans les messages de commit ou les descriptions de PR.
