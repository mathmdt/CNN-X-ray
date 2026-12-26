"""Étape 7 — L'effet X-ray dans le navigateur, avec Gradio.

Deux onglets :
  - Webcam : le navigateur envoie les images une par une, Python les transforme
    et les renvoie (« streaming »).
  - Photo  : une image fixe, l'effet sur toute la surface.

Différence avec app.py : plusieurs personnes peuvent ouvrir la page. Chaque visiteur
(« session ») a donc son propre XrayPipeline, sinon leurs suivis se mélangeraient.

Lancer :  python app_gradio.py   puis ouvrir http://127.0.0.1:7860
"""

import os
import tempfile
import threading

# Gradio enregistre chaque image renvoyée. On lui donne un dossier temporaire à nous,
# supprimé à l'arrêt : aucune image de ta webcam ne reste sur le disque.
# (À faire AVANT d'importer gradio, qui lit ce réglage au démarrage.)
_tmp = tempfile.TemporaryDirectory(prefix="cnn-xray-")
os.environ["GRADIO_TEMP_DIR"] = _tmp.name

import cv2
import gradio as gr

from xray.body import BodyTracker
from xray.hands import detect_image
from xray.pipeline import PALETTE_NAMES, XrayPipeline, get_renderer

PALETTE_CHOICES = [(name.capitalize(), name) for name in PALETTE_NAMES]
GESTURES = {"peace": "✌️ peace : palette suivante", "fist": "✊ fist : effet coupé", "palm": "🖐 palm : effet allumé", "like": "👍 like"}

_sessions: dict[str, XrayPipeline] = {}
_sessions_lock = threading.Lock()
_photo_lock = threading.Lock()  # les détecteurs de l'onglet Photo sont partagés
_photo_body = None


# ---------------------------------------------------------------- webcam

def _pipeline(request: gr.Request) -> XrayPipeline:
    with _sessions_lock:
        if request.session_hash not in _sessions:
            _sessions[request.session_hash] = XrayPipeline()
        return _sessions[request.session_hash]


def close_session(request: gr.Request):
    """Appelé quand l'onglet du navigateur se ferme : on libère les modèles."""
    with _sessions_lock:
        pipe = _sessions.pop(request.session_hash, None)
    if pipe:
        pipe.close()


def on_frame(image, palette, full, gestures, points, request: gr.Request):
    if image is None:
        return gr.skip(), gr.skip(), gr.skip()
    pipe = _pipeline(request)
    pipe.palette, pipe.full = palette, full
    pipe.use_gestures, pipe.show_points = gestures, points
    if not gestures:
        pipe.xray_on = True  # sans les gestes, rien ne permettrait de rallumer l'effet
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # Gradio travaille en RGB, OpenCV en BGR
    pipe.process(frame)
    # ✌️ a pu changer la palette : dans ce cas seulement, on met le bouton à jour
    new_palette = pipe.palette if pipe.palette != palette else gr.skip()
    status = GESTURES.get(pipe.gesture, "aucun geste")
    if not pipe.xray_on:
        status += " · effet coupé, montre 🖐 pour le rallumer"
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), new_palette, status


# ---------------------------------------------------------------- photo

def on_photo(image, palette):
    global _photo_body
    if image is None:
        return None
    k = min(1.0, 1280 / max(image.shape[:2]))  # les photos de téléphone sont immenses
    if k < 1:
        image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    with _photo_lock:
        if _photo_body is None:
            _photo_body = BodyTracker(video=False)
        hands, body = detect_image(frame, num_hands=2), _photo_body.detect(frame)
    if not hands and body is None:
        raise gr.Error("Je ne trouve ni main ni corps sur cette photo.")
    h, w = frame.shape[:2]
    get_renderer().apply(frame, hands, body, (0, 0, w, h), 1.0, palette)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- page

THEME = gr.themes.Base(
    primary_hue="blue", neutral_hue="slate",
    font=["Helvetica Neue", "Helvetica", "Arial", "sans-serif"],
)
CSS = """
.gradio-container { background: #03060f !important; }
#title h1 { font-weight: 300; letter-spacing: .04em; color: #d4e6fc; margin-bottom: 0; }
#title p { color: #8fa9d4; }
#out-cam, #out-photo { border: 1px solid #2c54aa; background: #01020a; }
"""
# Le design est pensé pour un fond noir, comme un négatoscope éteint : on force le mode sombre.
FORCE_DARK = "() => document.body.classList.add('dark')"

# Avec une vidéo, le dossier temporaire se remplirait vite : toutes les 30 s, on efface
# les images de plus de 60 s.
with gr.Blocks(title="CNN-X-ray", analytics_enabled=False, delete_cache=(30, 60)) as demo:
    gr.Markdown("# CNN-X-ray\nPasse devant la caméra : ton corps s'affiche en radiographie. "
                "Le squelette est une illustration, pas une vraie radio.", elem_id="title")

    with gr.Tab("Webcam"):
        with gr.Row():
            with gr.Column(scale=1, min_width=260):
                cam = gr.Image(
                    sources=["webcam"], streaming=True, type="numpy", format="jpeg", label="Ta caméra : autorise-la, puis « Enregistrer » pour lancer",
                    webcam_options=gr.WebcamOptions(mirror=True, constraints={
                        "video": {"width": {"ideal": 960}, "height": {"ideal": 540}}}),
                )
                palette_cam = gr.Radio(PALETTE_CHOICES, value=PALETTE_NAMES[0], label="Palette")
                full = gr.Checkbox(True, label="Plein écran (sinon, seulement dans le cadre)")
                gestures = gr.Checkbox(True, label="Commandes par gestes : ✌️ palette, ✊ coupe, 🖐 rallume")
                points = gr.Checkbox(False, label="Afficher les 21 points de la main")
            with gr.Column(scale=3):
                out_cam = gr.Image(label="Radiographie", format="jpeg", interactive=False, elem_id="out-cam",
                                   buttons=["fullscreen", "download"])
                status = gr.Textbox(label="Geste reconnu par ton CNN", interactive=False)
        cam.stream(
            on_frame, [cam, palette_cam, full, gestures, points], [out_cam, palette_cam, status],
            stream_every=0.04,       # au plus 25 images par seconde
            concurrency_limit=2,     # 2 visiteurs traités en même temps
            show_progress="hidden", api_visibility="private",
        )

    with gr.Tab("Photo"):
        with gr.Row():
            with gr.Column(scale=1, min_width=260):
                photo = gr.Image(sources=["upload", "clipboard"], type="numpy", label="Ta photo")
                palette_photo = gr.Radio(PALETTE_CHOICES, value=PALETTE_NAMES[0], label="Palette")
            with gr.Column(scale=2):
                out_photo = gr.Image(label="Radiographie", interactive=False, elem_id="out-photo",
                                     buttons=["fullscreen", "download"])
        gr.on([photo.change, palette_photo.change], on_photo, [photo, palette_photo], out_photo,
              api_visibility="private")

    demo.unload(close_session)


if __name__ == "__main__":
    get_renderer()  # on dessine l'atlas avant l'arrivée du premier visiteur
    demo.launch(theme=THEME, css=CSS, js=FORCE_DARK, ssr_mode=False)
