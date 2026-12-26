// CNN-X-ray dans le navigateur : la même chaîne que app.py, mais tout tourne ici.
//
//   webcam ─┬─ Hand Landmarker (21 points × 2 mains) ─┬─ cadre à la pince (frame.js)
//           │                                          ├─ CNN de gestes (gestures.js)
//           │                                          └─ os des mains (skeleton2d.js)
//           ├─ Face Landmarker (pose de la tête) ──────── crâne 3D (skull.js)
//           └─ Pose Landmarker (33 points + silhouette) ─ corps + chair
//                                     ↓
//                           rendu radio WebGL (xray-gl.js) + HUD

import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs";
import { PinchFrame } from "./frame.js";
import { GestureCNN } from "./gestures.js";
import { drawHandFlesh, Skeleton2D } from "./skeleton2d.js";
import { Skull3D } from "./skull.js";
import { XrayGL } from "./xray-gl.js";

const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const MODELS = "https://storage.googleapis.com/mediapipe-models/";
const PALETTE_NAMES = { bleu: "Bleu", film: "Film", ambre: "Ambre", neon: "Néon" };

const $ = (id) => document.getElementById(id);
const status = (t) => ($("status").textContent = t);

const state = {
  palette: localStorage.getItem("palette") || "bleu",
  full: false,
  gestures: true,
  debug: false,
  on: true,
  alpha: 0,
  gesture: null,
  gestureTime: 0,
  quietUntil: 0,
};

// ---------- Chargement ----------

async function loadSprites(meta) {
  const sprites = {};
  await Promise.all(
    Object.entries(meta.sprites).map(async ([name, b]) => {
      const img = new Image();
      img.src = `assets/${name}.png`;
      await img.decode();
      sprites[name] = { img, x0: b.x0, y0: b.y0, res: img.width / (b.x1 - b.x0) };
    }),
  );
  return sprites;
}

async function createTask(Task, vision, options) {
  // Carte graphique si possible, sinon processeur
  for (const delegate of ["GPU", "CPU"]) {
    try {
      return await Task.createFromOptions(vision, {
        ...options,
        baseOptions: { ...options.baseOptions, delegate },
      });
    } catch (err) {
      console.warn(`${Task.name} (${delegate}) :`, err);
    }
  }
  throw new Error(`Impossible de charger ${Task.name}`);
}

async function loadAll() {
  const meta = await fetch("assets/atlas.json").then((r) => r.json());
  status("Chargement des os et du crâne…");
  const [sprites, skull] = await Promise.all([loadSprites(meta), Skull3D.load()]);
  status("Chargement de la détection (MediaPipe)…");
  const vision = await FilesetResolver.forVisionTasks(MP);
  const [hands, face, pose] = await Promise.all([
    createTask(HandLandmarker, vision, {
      baseOptions: { modelAssetPath: MODELS + "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" },
      runningMode: "VIDEO",
      numHands: 2,
    }),
    createTask(FaceLandmarker, vision, {
      baseOptions: { modelAssetPath: MODELS + "face_landmarker/face_landmarker/float16/latest/face_landmarker.task" },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFacialTransformationMatrixes: true,
    }),
    createTask(PoseLandmarker, vision, {
      baseOptions: { modelAssetPath: MODELS + "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task" },
      runningMode: "VIDEO",
      numPoses: 1,
      outputSegmentationMasks: true,
    }),
  ]);
  status("Chargement de ton CNN de gestes…");
  let cnn = null;
  try {
    cnn = await GestureCNN.load();
  } catch (err) {
    console.warn("CNN de gestes indisponible :", err);
  }
  return { meta, sprites, skull, hands, face, pose, cnn };
}

// ---------- Interface ----------

function buildToolbar(meta) {
  const box = $("palettes");
  for (const name of Object.keys(meta.palettes)) {
    const stops = meta.palettes[name];
    const [r, g, b] = stops[Math.floor(stops.length * 0.6)][1];
    const btn = document.createElement("button");
    btn.className = "chip";
    btn.role = "radio";
    btn.dataset.palette = name;
    btn.innerHTML = `<span class="swatch" style="background:rgb(${r},${g},${b})"></span>${PALETTE_NAMES[name] || name}`;
    btn.onclick = () => setPalette(name);
    box.append(btn);
  }
  setPalette(state.palette in meta.palettes ? state.palette : "bleu");
  const toggle = (id, key, after) => {
    $(id).onclick = () => {
      state[key] = !state[key];
      $(id).setAttribute("aria-pressed", state[key]);
      after?.();
    };
  };
  toggle("full", "full");
  toggle("gestures", "gestures");
  toggle("debug", "debug");
  $("clear").onclick = () => app.frame.clear();
  $("fs").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen());
  window.addEventListener("keydown", (e) => {
    if (e.target.closest?.("input, textarea")) return;
    if (e.key === "f") $("full").click();
    else if (e.key === "p") nextPalette();
    else if (e.key === "d") $("debug").click();
    else if (e.key === "Escape" || e.key === "Backspace") $("clear").click();
  });
}

function setPalette(name) {
  state.palette = name;
  localStorage.setItem("palette", name);
  for (const b of document.querySelectorAll("[data-palette]")) b.setAttribute("aria-checked", b.dataset.palette === name);
}

function nextPalette() {
  const names = [...document.querySelectorAll("[data-palette]")].map((b) => b.dataset.palette);
  setPalette(names[(names.indexOf(state.palette) + 1) % names.length]);
}

// ---------- Boucle ----------

const app = {};

async function start() {
  $("go").disabled = true;
  $("go").textContent = "Ouverture de la caméra…";
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
  } catch (err) {
    $("go").disabled = false;
    $("go").textContent = "Réessayer";
    status(err.name === "NotAllowedError"
      ? "Caméra refusée : autorise-la dans la barre d'adresse, puis réessaie."
      : `Caméra indisponible (${err.name}).`);
    return;
  }
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  await video.play();
  const W = video.videoWidth;
  const H = video.videoHeight;
  app.video = video;
  app.W = W;
  app.H = H;
  for (const c of [$("gl"), $("hud")]) c.style.aspectRatio = `${W} / ${H}`;
  $("gl").style.width = $("hud").style.width = `min(100vw, calc(100vh * ${W / H}))`;
  $("hud").width = W;
  $("hud").height = H;
  app.hud = $("hud").getContext("2d");
  app.gl.setup(video, W, H);
  app.frame = new PinchFrame(W, H);
  // La silhouette est calculée sur une image miroir réduite, à la taille de la chair.
  app.poseCanvas = new OffscreenCanvas(app.gl.flesh.width, app.gl.flesh.height);
  app.poseCtx = app.poseCanvas.getContext("2d");
  app.maskImage = new ImageData(app.gl.flesh.width, app.gl.flesh.height);
  app.mask = null;
  app.body = null;
  app.frameNo = 0;
  app.lastTs = 0;
  app.fps = 0;
  app.times = {};
  app.errors = 0;

  $("start").hidden = true;
  document.body.classList.add("live");
  $("toolbar").hidden = false;
  const loop = () => {
    try {
      tick();
    } catch (err) {
      // une erreur ponctuelle (image vide, contexte perdu…) ne doit pas figer l'appli
      if (!app.errors++) console.error(err);
    }
    video.requestVideoFrameCallback ? video.requestVideoFrameCallback(loop) : requestAnimationFrame(loop);
  };
  loop();
}

function timed(name, fn) {
  const t0 = performance.now();
  const out = fn();
  app.times[name] = 0.8 * (app.times[name] || 0) + 0.2 * (performance.now() - t0);
  return out;
}

function tick() {
  const { video, W, H, gl } = app;
  const now = performance.now();
  const ts = Math.max(now, app.lastTs + 1); // MediaPipe veut des instants croissants
  const dt = app.lastTs ? (ts - app.lastTs) / 1000 : 0;
  app.lastTs = ts;
  if (dt) app.fps = 0.9 * app.fps + 0.1 / dt;
  const t = ts / 1000;

  // 1. Détection (coordonnées converties dans l'image miroir, en pixels)
  const handRes = timed("mains", () => app.hands.detectForVideo(video, ts));
  const hands = handRes.landmarks.map((lm, i) => ({
    key: handRes.handedness[i]?.[0]?.categoryName || i,
    points: lm.map((p) => [(1 - p.x) * W, p.y * H]),
  }));
  const face = timed("visage", () => app.face.detectForVideo(video, ts));
  if (app.frameNo++ % 2 === 0) timed("corps", () => detectBody(ts));

  // 2. Cadre à la pince, gestes
  app.frame.update(hands);
  if (app.frame.busy) state.quietUntil = now + 600; // pas de geste pendant qu'on trace
  if (state.gestures && app.cnn && hands.length && now > state.quietUntil) {
    app.cnn.update(video, hands[0].points);
    react(now);
  } else if (app.cnn) {
    app.cnn.update(video, null);
    state.gesture = null;
  }
  const target = state.on ? 1 : 0;
  state.alpha += Math.sign(target - state.alpha) * Math.min(Math.abs(target - state.alpha), dt * 5);

  // 3. Crâne 3D, os 2D, chair
  app.skull.update(face, W, H, t);
  const rect = state.full ? [0, 0, W, H] : app.frame.rect;
  const skull = app.skull.visible ? app.skull : null;
  const P = hands.map((h) => h.points);
  timed("rendu", () => {
    const { draws } = app.skeleton.build(P, app.body, {
      skull3d: !!skull,
      skull3dBase: skull ? skull.basePx(H) : null,
    });
    gl.drawBones(draws, app.sprites);
    gl.drawFlesh(app.mask, (ctx, k) => {
      for (const p of P) drawHandFlesh(ctx, p, !app.body, k);
    });
    gl.render({ rect, alpha: state.alpha, palette: state.palette, skull, time: t });
  });

  drawHud(hands, rect);
}

function detectBody(ts) {
  const { poseCtx, poseCanvas, video } = app;
  const w = poseCanvas.width;
  const h = poseCanvas.height;
  poseCtx.setTransform(-1, 0, 0, 1, w, 0); // miroir
  poseCtx.drawImage(video, 0, 0, w, h);
  const res = app.pose.detectForVideo(poseCanvas, ts);
  const lm = res.landmarks?.[0];
  const mask = res.segmentationMasks?.[0];
  if (!lm || !mask) {
    app.body = null;
    app.mask = null;
    res.segmentationMasks?.forEach((m) => m.close());
    return;
  }
  const m = mask.getAsFloat32Array();
  const px = app.maskImage.data;
  for (let i = 0; i < m.length; i++) {
    const v = m[i] > 0.5 ? 255 : Math.round(m[i] * 2 * 255 * m[i]); // bord net, comme le seuil Python
    px[i * 4] = px[i * 4 + 1] = px[i * 4 + 2] = v;
    px[i * 4 + 3] = 255;
  }
  mask.close();
  app.mask = app.maskImage;
  const { W, H } = app;
  const k = w / W;
  app.body = {
    points: lm.map((p) => [p.x * W, p.y * H]),
    visibility: lm.map((p) => p.visibility ?? 1),
    inside: (x, y) => {
      const i = Math.floor(y * k) * w + Math.floor(x * k);
      return x >= 0 && y >= 0 && x < W && y < H && px[i * 4] > 100;
    },
  };
}

function react(now) {
  const previous = state.gesture;
  state.gesture = app.cnn.label;
  if (state.gesture === previous) return;
  state.gestureTime = now;
  if (state.gesture === "peace") nextPalette();
  else if (state.gesture === "fist") state.on = false;
  else if (state.gesture === "palm") state.on = true;
}

// ---------- HUD : le cadre, les pinces, les mesures ----------

const GESTURE_LABEL = { peace: "✌️ palette suivante", fist: "✊ effet coupé", palm: "🖐 effet allumé", like: "👍", no_gesture: "" };

function drawHud(hands, rect) {
  const ctx = app.hud;
  const { W, H } = app;
  const u = Math.max(W, H) / 1280; // unité : 1 px pour une image de 1280 px de large
  ctx.clearRect(0, 0, W, H);
  ctx.font = `${11 * u}px ui-monospace, Menlo, monospace`;
  ctx.textBaseline = "top";

  const fr = app.frame;
  if (rect && !state.full) {
    const [x0, y0, x1, y1] = rect;
    const drawing = fr.state === "drawing";
    const moving = fr.state === "moving";
    ctx.strokeStyle = `rgba(235, 242, 255, ${drawing ? 0.95 : 0.75})`;
    ctx.lineWidth = 1.2 * u;
    ctx.setLineDash([7 * u, 6 * u]);
    ctx.lineDashOffset = -performance.now() / 60;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.setLineDash([]);
    // coins en équerre
    const c = Math.min(22 * u, (x1 - x0) / 3, (y1 - y0) / 3);
    ctx.lineWidth = 2.4 * u;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
    ctx.beginPath();
    for (const [x, y, sx, sy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) {
      ctx.moveTo(x, y + sy * c);
      ctx.lineTo(x, y);
      ctx.lineTo(x + sx * c, y);
    }
    ctx.stroke();
    // étiquette
    ctx.fillStyle = "rgba(235, 242, 255, 0.9)";
    const label = drawing ? "TRACÉ" : moving ? "DÉPLACEMENT" : "X-RAY";
    ctx.fillText(`${label}  ${Math.round(x1 - x0)}×${Math.round(y1 - y0)}`, x0 + 2 * u, y1 + 8 * u);
    // pose de la tête, à côté du cadre
    if (app.skull.visible) {
      const a = app.skull.angles();
      const lines = [`YAW   ${fmt(a.yaw)}°`, `PITCH ${fmt(a.pitch)}°`, `ROLL  ${fmt(a.roll)}°`, `ÉCH.  ${(app.skull.scale / u).toFixed(1)} px/cm`];
      const right = x1 + 12 * u + 120 * u < W;
      ctx.textAlign = right ? "left" : "right";
      lines.forEach((l, i) => ctx.fillText(l, right ? x1 + 12 * u : x0 - 12 * u, y0 + 2 * u + i * 15 * u));
      ctx.textAlign = "left";
    }
  }

  // Pinces : un anneau qui se referme à mesure que pouce et index se rapprochent
  for (const h of hands) {
    const P = h.points;
    const size = Math.max(Math.hypot(P[0][0] - P[9][0], P[0][1] - P[9][1]), 1);
    const d = Math.hypot(P[4][0] - P[8][0], P[4][1] - P[8][1]) / size;
    const m = [(P[4][0] + P[8][0]) / 2, (P[4][1] + P[8][1]) / 2];
    const on = fr.pinching.get(h.key);
    if (!on && d > 0.9) continue;
    ctx.beginPath();
    ctx.arc(m[0], m[1], (on ? 5 : 6 + 22 * Math.min(d, 0.9)) * u, 0, Math.PI * 2);
    ctx.lineWidth = 1.5 * u;
    ctx.strokeStyle = on ? "rgba(255,255,255,0.95)" : "rgba(255,255,255,0.45)";
    if (on) {
      ctx.fillStyle = "rgba(255,255,255,0.9)";
      ctx.fill();
    }
    ctx.stroke();
  }

  // Geste reconnu (bref)
  const g = state.gesture && GESTURE_LABEL[state.gesture];
  if (g && performance.now() - state.gestureTime < 1500) {
    ctx.font = `${15 * u}px "Helvetica Neue", Helvetica, Arial, sans-serif`;
    ctx.textAlign = "center";
    ctx.fillStyle = "rgba(255,255,255,0.92)";
    ctx.fillText(g, W / 2, 74 * u);
    ctx.textAlign = "left";
  }

  if (state.debug) {
    ctx.fillStyle = "rgba(143, 182, 255, 0.95)";
    for (const h of hands) for (const p of h.points) ctx.fillRect(p[0] - 2 * u, p[1] - 2 * u, 4 * u, 4 * u);
    ctx.font = `${11 * u}px ui-monospace, Menlo, monospace`;
    ctx.fillStyle = "rgba(235, 242, 255, 0.9)";
    const t = app.times;
    const lines = [
      `${app.fps.toFixed(0)} FPS · ${app.W}×${app.H}`,
      `mains ${t.mains?.toFixed(1)} ms · visage ${t.visage?.toFixed(1)} ms · corps ${t.corps?.toFixed(1)} ms`,
      `rendu ${t.rendu?.toFixed(1)} ms · CNN ${app.cnn ? app.cnn.ms.toFixed(0) + " ms" : "—"}`,
      `geste ${app.cnn?.label ?? "—"} (${((app.cnn?.conf ?? 0) * 100).toFixed(0)} %) · cadre ${fr.state}`,
    ];
    lines.forEach((l, i) => ctx.fillText(l, 14 * u, H - 74 * u + i * 15 * u));
  }

  $("hint").hidden = !!rect || state.full;
}

const fmt = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(0).padStart(2, "0");

// ---------- Démarrage ----------

(async () => {
  try {
    const loaded = await loadAll();
    Object.assign(app, loaded);
    app.gl = new XrayGL($("gl"), loaded.meta.palettes);
    app.skeleton = new Skeleton2D(loaded.meta);
    buildToolbar(loaded.meta);
    status(loaded.cnn ? "Prêt." : "Prêt (sans le CNN de gestes).");
    $("go").disabled = false;
    $("go").textContent = "Activer la caméra";
    $("go").onclick = start;
    window.__xray = { app, state }; // pour les tests
  } catch (err) {
    console.error(err);
    status(`Erreur de chargement : ${err.message}`);
  }
})();
