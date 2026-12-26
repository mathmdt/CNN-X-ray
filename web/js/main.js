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
import { Hands3D } from "./hand3d.js";
import { Skull3D } from "./skull.js";
import { XrayGL } from "./xray-gl.js";

const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const MODELS = "https://storage.googleapis.com/mediapipe-models/";
const PALETTE_NAMES = { bleu: "Bleu", film: "Film", ambre: "Ambre", neon: "Néon" };

const $ = (id) => document.getElementById(id);
// Pas de texte à l'écran : l'anneau autour de la lentille montre la progression,
// et le message reste lisible pour les lecteurs d'écran et en infobulle.
const status = (t, progress) => {
  $("status").textContent = t;
  $("go").title = t;
  $("go").setAttribute("aria-label", t);
  if (progress !== undefined) $("go").style.setProperty("--p", progress);
};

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
  flesh: false, // squelette seul (true : silhouette de chair, comme la version Python)
  veil: 0.62,   // voile noir du cadre : on devine la vidéo derrière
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
  status("Chargement des os et du crâne…", 0.15);
  const [sprites, skull] = await Promise.all([loadSprites(meta), Skull3D.load()]);
  const hands3d = await Hands3D.load(skull.materials);
  skull.scene.add(hands3d.scene); // crâne et mains 3D dans la même scène radio
  status("Chargement de la détection (MediaPipe)…", 0.35);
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
  status("Chargement de ton CNN de gestes…", 0.75);
  let cnn = null;
  try {
    cnn = await GestureCNN.load();
  } catch (err) {
    console.warn("CNN de gestes indisponible :", err);
  }
  return { meta, sprites, skull, hands3d, hands, face, pose, cnn };
}

// ---------- Interface ----------

function buildToolbar(meta) {
  const box = $("palettes");
  for (const name of Object.keys(meta.palettes)) {
    const stops = meta.palettes[name];
    const [r, g, b] = stops[Math.floor(stops.length * 0.6)][1];
    const btn = document.createElement("button");
    btn.className = "icon";
    btn.role = "radio";
    btn.dataset.palette = name;
    btn.title = `Palette ${PALETTE_NAMES[name] || name} (p)`;
    btn.setAttribute("aria-label", `Palette ${PALETTE_NAMES[name] || name}`);
    btn.innerHTML = `<span class="swatch" style="background:radial-gradient(circle at 35% 30%, rgb(${Math.min(r + 70, 255)},${Math.min(g + 70, 255)},${Math.min(b + 70, 255)}), rgb(${r},${g},${b}) 60%)"></span>`;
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
    else if (e.key === "Escape" || e.key === "Backspace") app.frame.removeLast(); // le cadre de devant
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
  $("go").classList.remove("error");
  status("Ouverture de la caméra…");
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
  } catch (err) {
    $("go").disabled = false;
    $("go").classList.add("error");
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

  // La souris (ou un doigt sur écran tactile) peut aussi tracer, déplacer, redimensionner
  const gl = $("gl");
  const toPx = (e) => {
    const r = gl.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H];
  };
  gl.addEventListener("pointerdown", (e) => {
    gl.setPointerCapture(e.pointerId);
    app.frame.pointerDown(toPx(e));
  });
  gl.addEventListener("pointermove", (e) => {
    app.frame.pointerMove(toPx(e));
    const h = app.frame.hover?.kind;
    gl.style.cursor = app.frame.grab?.mouse ? (h === "move" ? "grabbing" : gl.style.cursor)
      : h === "move" ? "grab" : h === "corner" || h === "edge" ? cursorFor(app.frame.hover) : "crosshair";
  });
  gl.addEventListener("pointerup", () => app.frame.pointerUp());
  gl.addEventListener("dblclick", (e) => app.frame.removeAt(toPx(e))); // double-clic : supprimer
  gl.addEventListener("pointercancel", () => app.frame.pointerUp());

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

function cursorFor(g) {
  if (g.kind === "edge") return g.ix !== null ? "ew-resize" : "ns-resize";
  return (g.ix === 0) === (g.iy === 1) ? "nwse-resize" : "nesw-resize";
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
  app.frame.update(hands, t);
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
  app.skull.group.visible = app.skull.visible;
  app.hands3d.update(handRes.landmarks.map((lm, i) => ({ key: hands[i].key, lm })), W, H, t);
  const rects = state.full ? [[0, 0, W, H]] : app.frame.rects;
  const skull = app.skull.visible ? app.skull : null;
  const P = hands.map((h) => h.points);
  timed("rendu", () => {
    const { draws } = app.skeleton.build(P, app.body, {
      skull3d: !!skull,
      skull3dBase: skull ? skull.basePx(H) : null,
      hands3d: true,
    });
    gl.drawBones(draws, app.sprites);
    if (state.flesh) {
      gl.drawFlesh(app.mask, (ctx, k) => {
        for (const p of P) drawHandFlesh(ctx, p, !app.body, k);
      });
    }
    gl.render({ rects, flesh: state.flesh ? 1 : 0, veil: state.veil, alpha: state.alpha, palette: state.palette, scene3d: app.skull.scene, has3d: !!skull || app.hands3d.count > 0, time: t });
  });

  drawHud(hands, rects);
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

function drawHud(hands, rects) {
  const ctx = app.hud;
  const { W, H } = app;
  const u = Math.max(W, H) / 1280; // unité : 1 px pour une image de 1280 px de large
  ctx.clearRect(0, 0, W, H);
  ctx.font = `${11 * u}px ui-monospace, Menlo, monospace`;
  ctx.textBaseline = "top";

  const fr = app.frame;
  if (!state.full) {
    const head = app.skull.visible ? app.skull.centerPx(H) : null;
    let angleRect = null;
    rects.forEach((rect, i) => {
      const front = i === rects.length - 1;
      drawFrame(ctx, rect, u, front, front && fr.leaving);
      if (fr.hover && fr.hover.index === i) drawHandle(ctx, fr.hover, rect, u, !!fr.grab);
      if (head && head[0] > rect[0] && head[0] < rect[2] && head[1] > rect[1] && head[1] < rect[3]) angleRect = rect;
    });
    // pose de la tête, à côté du cadre où elle se trouve
    if (angleRect) {
      const [x0, y0, x1] = angleRect;
      const a = app.skull.angles();
      const lines = [`YAW   ${fmt(a.yaw)}°`, `PITCH ${fmt(a.pitch)}°`, `ROLL  ${fmt(a.roll)}°`, `ÉCH.  ${(app.skull.scale / u).toFixed(1)} px/cm`];
      const right = x1 + 12 * u + 120 * u < W;
      ctx.fillStyle = "rgba(235, 242, 255, 0.9)";
      ctx.textAlign = right ? "left" : "right";
      lines.forEach((l, k) => ctx.fillText(l, right ? x1 + 12 * u : x0 - 12 * u, y0 + 2 * u + k * 15 * u));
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

  $("hint").hidden = rects.length > 0 || state.full;
}

/** Un cadre : pointillés, coins en équerre, étiquette. Celui de devant est plus marqué. */
function drawFrame(ctx, [x0, y0, x1, y1], u, front, leaving) {
  const fr = app.frame;
  const drawing = front && fr.state === "drawing";
  const ink = leaving ? "255, 130, 120" : "235, 242, 255";
  ctx.strokeStyle = `rgba(${ink}, ${drawing ? 0.95 : front ? 0.75 : 0.45})`;
  ctx.lineWidth = 1.2 * u;
  ctx.setLineDash([7 * u, 6 * u]);
  ctx.lineDashOffset = front ? -performance.now() / 60 : 0;
  ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  ctx.setLineDash([]);
  const c = Math.min(22 * u, (x1 - x0) / 3, (y1 - y0) / 3);
  ctx.lineWidth = (front ? 2.4 : 1.8) * u;
  ctx.strokeStyle = `rgba(${leaving ? ink : "255, 255, 255"}, ${front ? 0.95 : 0.6})`;
  ctx.beginPath();
  for (const [x, y, sx, sy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) {
    ctx.moveTo(x, y + sy * c);
    ctx.lineTo(x, y);
    ctx.lineTo(x + sx * c, y);
  }
  ctx.stroke();
  if (!front) return;
  ctx.fillStyle = `rgba(${ink}, 0.9)`;
  const label = leaving ? "SUPPRIMER" : { drawing: "TRACÉ", moving: "DÉPLACEMENT", resizing: "TAILLE" }[fr.state] || "X-RAY";
  const n = fr.rects.length > 1 ? `${fr.rects.length}×  ` : "";
  ctx.fillText(`${label}  ${n}${Math.round(x1 - x0)}×${Math.round(y1 - y0)}`, x0 + 2 * u, y1 + 8 * u);
}

/** Montre ce que la main (ou la souris) saisit ou saisirait : coin, bord ou tout le cadre. */
function drawHandle(ctx, g, [x0, y0, x1, y1], u, held) {
  if (!g) return;
  ctx.save();
  ctx.strokeStyle = held ? "rgba(255, 255, 255, 1)" : "rgba(255, 255, 255, 0.7)";
  ctx.shadowColor = "rgba(200, 215, 240, 0.9)";
  ctx.shadowBlur = (held ? 14 : 8) * u;
  ctx.lineWidth = (held ? 4 : 3) * u;
  ctx.lineCap = "round";
  const X = [x0, null, x1];
  const Y = [null, y0, null, y1];
  ctx.beginPath();
  if (g.kind === "corner") {
    const x = X[g.ix], y = Y[g.iy];
    const c = Math.min(34 * u, (x1 - x0) / 2.5, (y1 - y0) / 2.5);
    const sx = g.ix === 0 ? 1 : -1, sy = g.iy === 1 ? 1 : -1;
    ctx.moveTo(x, y + sy * c);
    ctx.lineTo(x, y);
    ctx.lineTo(x + sx * c, y);
  } else if (g.kind === "edge") {
    if (g.ix !== null) {
      const x = X[g.ix], m = (y0 + y1) / 2, h = Math.min(60 * u, (y1 - y0) / 3);
      ctx.moveTo(x, m - h);
      ctx.lineTo(x, m + h);
    } else {
      const y = Y[g.iy], m = (x0 + x1) / 2, w = Math.min(60 * u, (x1 - x0) / 3);
      ctx.moveTo(m - w, y);
      ctx.lineTo(m + w, y);
    }
  } else if (g.kind === "move") {
    // une croix de déplacement au centre
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, a = 10 * u;
    ctx.moveTo(cx - a, cy); ctx.lineTo(cx + a, cy);
    ctx.moveTo(cx, cy - a); ctx.lineTo(cx, cy + a);
  }
  // liseré sombre dessous, trait blanc lumineux dessus : visible sur la vidéo comme sur la radio
  const w = ctx.lineWidth;
  ctx.shadowBlur = 0;
  ctx.strokeStyle = "rgba(0, 0, 0, 0.55)";
  ctx.lineWidth = w + 3 * u;
  ctx.stroke();
  ctx.strokeStyle = held ? "rgba(255, 255, 255, 1)" : "rgba(255, 255, 255, 0.8)";
  ctx.shadowBlur = (held ? 16 : 9) * u;
  ctx.lineWidth = w;
  ctx.stroke();
  ctx.restore();
}

const fmt = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(0).padStart(2, "0");

// ---------- Démarrage ----------

$("info").onclick = () => {
  const open = $("credits").hidden;
  $("credits").hidden = !open;
  $("info").setAttribute("aria-expanded", open);
};

(async () => {
  try {
    const loaded = await loadAll();
    Object.assign(app, loaded);
    app.gl = new XrayGL($("gl"), loaded.meta.palettes);
    app.skeleton = new Skeleton2D(loaded.meta);
    buildToolbar(loaded.meta);
    status(loaded.cnn ? "Activer la caméra" : "Activer la caméra (sans le CNN de gestes)", 1);
    $("go").disabled = false;
    $("go").onclick = start;
    window.__xray = { app, state }; // pour les tests
  } catch (err) {
    console.error(err);
    $("go").classList.add("error");
    status(`Erreur de chargement : ${err.message}`);
  }
})();
