# CNN-X-ray

Projet d'apprentissage CNN de Mathilde (niveau intermédiaire en deep learning). Réponds et commente le code en français, et explique les concepts au fil de l'eau.

## But
Webcam en direct : un cadre est dessiné à l'écran ; quand la main ou le corps y passe, il s'affiche en radiographie (fond sombre, os bleutés lumineux). Inspiré d'un reel d'elivtley.

## Pipeline (par frame, cible 30 FPS sur CPU, Mac M-series)
1. `xray/capture.py` — OpenCV : webcam, miroir, BGR → RGB. FAIT.
2. `xray/hands.py` — MediaPipe Hand Landmarker : 21 points. FAIT (lissage One Euro Filter à ajouter).
3. `xray/frame_zone.py` — cadre X-ray, test d'entrée (centre de paume, nez ou épaules), hystérésis, fondu, plein écran. FAIT.
4. `xray/body.py` — MediaPipe Pose Landmarker : 33 points + masque de silhouette, dans un thread en parallèle des mains. FAIT.
   `xray/bones.py` — atlas d'os dessinés une fois au démarrage (en mm, bords plus denses que le centre). FAIT.
   `xray/render.py` — `XrayRenderer` : chair + os additionnés dans une image de densité, halo, grain, puis palette (bleu, film, ambre, neon). FAIT, à valider à la webcam.
5. `gestures/` — CNN de gestes perso : HaGRID (Hugging Face datasets) + timm (MobileNetV3/ResNet-18), fine-tuning, inférence une frame sur 4. FAIT (prepare_data.py, train.py, predict.py), 94,7 % en validation avec 15 epochs. Gestes : peace = palette suivante, fist = coupe l effet, palm = effet normal.
6. `xray/pipeline.py` — `XrayPipeline` : moteur commun (détection, geste, rendu) utilisé par `app.py` et `app_gradio.py`. FAIT.
7. `app_gradio.py` — interface Gradio (onglets Webcam et Photo), un pipeline par visiteur. FAIT en local ; à faire : publication sur un Space Hugging Face.

8. `web/` — version navigateur (statique) : three.js + MediaPipe Tasks (mains, visage, corps) + CNN de gestes en ONNX (onnxruntime-web). Cadre tracé à la pince des deux mains (figé au lâcher, déplaçable d'une main), crâne 3D NIH (CC BY) posé sur la tête, rendu radio en shader. EN COURS : à tester à la webcam ; ensuite mains 3D, puis corps 3D, puis Space HF statique.
   `python -m web.export_assets` (atlas + ONNX), `python -m web.prepare_skull` (crâne allégé depuis `data/models/`), `python -m web.prepare_hand` (27 os de la main reconnus et allégés). Modèles NIH d'origine dans `data/models/` (non versionné) : crâne 3DPX-020591, main 3DPX-016815, squelette entier 3DPX-016838 (pas encore utilisé). Lancer : `python -m http.server 8765 --directory web`, puis http://127.0.0.1:8765.

## Conventions
- Lancer : `python app.py` (option `--camera N` ; `--list` pour lister ; sur ce Mac la caméra 0 peut être l iPhone via Continuity Camera), quitter avec `q`. Touches : `f` plein écran, `p` palette, `d` debug (points et FPS).
- Interface web : `python app_gradio.py`, puis http://127.0.0.1:7860.
- Venv local `.venv`, dépendances dans `requirements.txt`.
- Repo GitHub : github.com/mathmdt/CNN-X-ray (privé).
- Avancer étape par étape ; Mathilde teste chaque étape à la webcam avant la suivante.

## Git
- Commits et PR au nom de Mathilde uniquement : aucune ligne "Co-Authored-By: Claude", aucune mention de Claude ou de Claude Code dans les messages de commit ou les descriptions de PR.
