// Ton CNN de gestes (MobileNetV3, 94,7 % en validation), exporté en ONNX et exécuté
// dans le navigateur par onnxruntime-web (WebAssembly). Mêmes étapes qu'en Python :
//   1. recadrer la main dans un carré avec 25 % de marge (comme crop_hand) ;
//   2. image 224 × 224 en miroir (app.py travaille sur l'image en miroir) ;
//   3. normaliser avec la moyenne / l'écart-type d'ImageNet, format CHW ;
//   4. softmax, puis vote sur les 5 dernières prédictions sûres (≥ 0,6).

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.mjs";

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const SIZE = 224;

export class GestureCNN {
  static async load(base = "assets/") {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
    ort.env.wasm.numThreads = 1; // le multithread demande des en-têtes COOP/COEP
    const [session, classes] = await Promise.all([
      ort.InferenceSession.create(base + "gestures.onnx", { executionProviders: ["wasm"] }),
      fetch(base + "gestures.json").then((r) => r.json()),
    ]);
    return new GestureCNN(session, classes);
  }

  constructor(session, classes) {
    this.session = session;
    this.classes = classes;
    this.canvas = new OffscreenCanvas(SIZE, SIZE);
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    this.input = new Float32Array(3 * SIZE * SIZE);
    this.votes = [];
    this.label = null;
    this.conf = 0;
    this.busy = false;
    this.frame = 0;
    this.ms = 0;
  }

  /**
   * video : la vidéo d'origine (non miroir) ; hand : 21 points [x, y] en pixels de
   * l'image miroir. Lance le CNN une frame sur `every`, sans bloquer l'affichage.
   */
  update(video, hand, every = 4) {
    if (!hand) {
      this.votes = [];
      this.label = null;
      this.conf = 0;
      return;
    }
    if (this.frame++ % every || this.busy) return;
    const W = video.videoWidth;
    const xs = hand.map((p) => p[0]);
    const ys = hand.map((p) => p[1]);
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2;
    const cy = (Math.min(...ys) + Math.max(...ys)) / 2;
    const side = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * 1.5;
    if (side < 16) return;

    // Le carré dans l'image miroir → le même carré, retourné, dans la vidéo d'origine.
    const ctx = this.ctx;
    ctx.fillStyle = "#000"; // bord de l'image : on complète en noir, comme copyMakeBorder
    ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.save();
    ctx.translate(SIZE, 0);
    ctx.scale(-SIZE / side, SIZE / side);
    ctx.drawImage(video, -(W - cx - side / 2), -(cy - side / 2));
    ctx.restore();

    const px = ctx.getImageData(0, 0, SIZE, SIZE).data;
    const n = SIZE * SIZE;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) this.input[c * n + i] = (px[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
    this.busy = true;
    const t0 = performance.now();
    this.session
      .run({ image: new ort.Tensor("float32", this.input, [1, 3, SIZE, SIZE]) })
      .then((out) => {
        const z = out.logits.data;
        const m = Math.max(...z);
        const e = Array.from(z, (v) => Math.exp(v - m));
        const s = e.reduce((a, b) => a + b, 0);
        let best = 0;
        for (let i = 1; i < e.length; i++) if (e[i] > e[best]) best = i;
        this.conf = e[best] / s;
        if (this.conf >= 0.6) {
          this.votes.push(this.classes[best]);
          if (this.votes.length > 5) this.votes.shift();
        }
        if (this.votes.length) {
          const count = {};
          for (const v of this.votes) count[v] = (count[v] || 0) + 1;
          this.label = Object.entries(count).sort((a, b) => b[1] - a[1])[0][0];
        }
        this.ms = performance.now() - t0;
      })
      .catch((err) => console.warn("CNN de gestes :", err))
      .finally(() => (this.busy = false));
  }
}
