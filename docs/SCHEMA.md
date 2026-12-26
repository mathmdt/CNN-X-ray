# Schéma détaillé — CNN-X-ray

GitHub affiche directement ces diagrammes (Mermaid). Voir aussi la [fiche récap](RECAP.md).

## 1. Vue d'ensemble du projet

```mermaid
flowchart LR
  subgraph DATA["Données et modèles (préparés une fois)"]
    HAGRID[("HaGRID<br/>photos de gestes")]
    NIH[("NIH 3D<br/>crâne · main · squelette<br/>data/models/")]
  end

  subgraph TRAIN["Entraînement du CNN (gestures/)"]
    PREP["prepare_data.py<br/>recadrage des mains"] --> TR["train.py<br/>MobileNetV3 (timm)<br/>fine-tuning 15 epochs"]
    TR --> PT[("models/gestures.pt<br/>94,7 % val.")]
  end

  subgraph EXPORT["Préparation des assets (web/*.py)"]
    EXP["export_assets.py<br/>atlas d'os + ONNX"]
    PSK["prepare_skull.py<br/>orientation, échelle,<br/>repères anatomiques"]
    PHD["prepare_hand.py<br/>54 → 27 os reconnus,<br/>articulations 0–20"]
  end

  HAGRID --> PREP
  PT --> EXP
  PT --> PY
  NIH --> PSK --> SKA[("skull.glb + .json")]
  NIH --> PHD --> HDA[("hand.bin + .json")]
  EXP --> ONNX[("gestures.onnx<br/>atlas.png/json")]

  subgraph APPS["Applications"]
    PY["Python : app.py / app_gradio.py<br/>(xray/pipeline.py)"]
    WEB["Navigateur : web/index.html<br/>(three.js + MediaPipe + ONNX)"]
  end
  ONNX --> WEB
  SKA --> WEB
  HDA --> WEB
```

## 2. Version Python : une image de la webcam

```mermaid
flowchart TD
  CAM["capture.py<br/>webcam, miroir, BGR→RGB"] --> HANDS["hands.py<br/>MediaPipe Hands : 21 points"]
  CAM --> BODY["body.py (thread)<br/>MediaPipe Pose : 33 points + masque"]
  HANDS --> ZONE["frame_zone.py<br/>la main/le corps entre-t-il<br/>dans le cadre ? hystérésis, fondu"]
  BODY --> ZONE
  HANDS --> CNN["gestures/predict.py<br/>CNN une image sur 4"]
  CNN -->|"✌️ palette · ✊ off · 🖐 on"| PIPE
  ZONE --> PIPE["pipeline.py<br/>XrayPipeline"]
  BONES["bones.py<br/>atlas d'os en mm"] --> REND
  PIPE --> REND["render.py<br/>densité chair + os → halo → grain → palette"]
  REND --> OUT["fenêtre OpenCV (app.py)<br/>ou Gradio (app_gradio.py)"]
```

## 3. Version navigateur : la boucle `tick()` (web/js/main.js)

```mermaid
flowchart TD
  V["Vidéo webcam 1280×720<br/>(requestVideoFrameCallback)"] --> MH["Hand Landmarker<br/>21 points × 2 mains"]
  V --> MF["Face Landmarker<br/>matrice de pose 4×4"]
  V --> MP["Pose Landmarker<br/>(1 image sur 2)"]
  V --> GC["gestures.js<br/>CNN ONNX + vote sur 5"]

  MH --> PF["frame.js · PinchFrame<br/>pinces → cadres (≤ 8)"]
  MH --> H3["hand3d.js · Hands3D<br/>27 os posés sur les points"]
  MF --> SK["skull.js · Skull3D<br/>crâne posé sur la tête"]
  MP --> S2["skeleton2d.js<br/>torse, bras, avant-bras (2D)"]
  GC -->|"palette / on / off"| ST["state"]

  H3 --> SCN["scène three.js commune"]
  SK --> SCN
  SCN --> RT["rendu additif → HalfFloat RT<br/>densité = gain / max(|n·v|, 0,2)"]
  S2 --> BC["canvas des os 2D"]

  RT --> CMP
  BC --> CMP
  PF -->|"rects[]"| CMP
  ST --> CMP
  CMP["xray-gl.js · shader COMPOSITE<br/>dans un cadre ? → os + halo + grain<br/>→ LUT palette → voile noir 62 %"] --> SCREEN["écran (#gl)"]
  PF --> HUD["HUD (#hud)<br/>pointillés, coins, poignées,<br/>angles de la tête"]
```

## 4. Les cadres : machine à états (web/js/frame.js)

```mermaid
stateDiagram-v2
  [*] --> idle
  idle --> drawing: 2 pinces (ou glisser souris)
  frozen --> drawing: 2 pinces → NOUVEAU cadre
  drawing --> frozen: lâcher (taille ≥ 60 px)
  drawing --> idle: lâcher trop petit et aucun autre cadre
  frozen --> moving: 1 pince à l'intérieur
  frozen --> resizing: 1 pince sur un coin / un bord
  moving --> frozen: lâcher dans l'image
  moving --> frozen: lâcher hors de l'image → supprimé
  resizing --> frozen: lâcher
  frozen --> idle: dernier cadre supprimé (double-clic, Échap, bouton)
```

Robustesse de la pince :

```mermaid
flowchart LR
  D["distance pouce–index<br/>÷ taille de la main"] --> H{"hystérésis"}
  H -->|"< 0,30"| ON["pince fermée"]
  H -->|"> 0,46 pendant 80 ms"| OFF["pince ouverte"]
  ON --> F["point lissé<br/>One Euro (reset si saut > 12 %)"]
  F --> G["main perdue < 180 ms :<br/>la pince tient"]
```

## 5. Poser un os 3D de la main (web/js/hand3d.js)

```mermaid
flowchart LR
  R["Modèle (repos)<br/>articulations A_r, B_r"] --> FR["repère de l'os<br/>d = direction, a ⟂ d, n = a × d"]
  L["Points MediaPipe<br/>A_t, B_t (x, y, z)"] --> FT["même repère<br/>sur la main détectée"]
  FR --> M["M = T(A_t) · [s·a_t, (L_t/L_r)·d_t, s·n_t] · [a_r, d_r, n_r]ᵀ · T(−A_r)"]
  FT --> M
  C{"chiralité<br/>main gauche ?"} -->|"oui : n → −n (miroir)"| M
  M --> B["os placé dans la scène"]
```

## 6. Shader de composition (par pixel)

```mermaid
flowchart TD
  P["pixel (u, v)"] --> IN{"dans un des cadres ?"}
  IN -->|non| VID["vidéo telle quelle"]
  IN -->|oui| D["d = os 2D + 0,92·(1 − e^(−1,3·3D))<br/>+ 0,22·halo"]
  D --> BONE["opacité os = smoothstep(0,04 ; 0,34 ; d)"]
  D --> LUT["couleur = LUT palette(d + grain)"]
  VID2["vidéo × (1 − 0,62) + grain"] --> MIX
  BONE --> MIX["mix(voile noir, couleur os, opacité)"]
  LUT --> MIX
  MIX --> FADE["mix(vidéo, résultat, alpha du fondu)"]
```
