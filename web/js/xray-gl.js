// Le rendu radio sur la carte graphique (WebGL, via three.js), traduit de xray/render.py.
//
// Comme en Python, on construit une image de DENSITÉ (0 = rien, 1 = os très dense),
// puis une palette la colore. Sources de densité, additionnées :
//   1. la chair : masque du corps (MediaPipe) + mains dessinées, épaisse au centre ;
//   2. les os 2D : l'atlas dessiné en Python, posé sur les points du squelette ;
//   3. le crâne 3D : rendu à part dans une texture (voir skull.js) ;
//   4. un halo (les os floutés) et le grain du film.
// Les flous larges utilisent les mipmaps : la carte graphique garde des copies de
// l'image à 1/2, 1/4, 1/8… de la taille, et lire un petit niveau revient à flouter.

import * as THREE from "three";

const QUAD_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

const COMPOSITE = /* glsl */ `
  uniform sampler2D tVideo, tFlesh, tBones, tSkull, tLut;
  #define MAX_FRAMES 8
  uniform vec4 uRects[MAX_FRAMES]; // cadres en coordonnées de texture : u0, v0, u1, v1
  uniform float uSizes[MAX_FRAMES]; // plus grand côté de chaque cadre, en pixels
  uniform int uCount;
  uniform vec2 uRes;       // taille de l'image en pixels
  uniform float uAlpha, uTime, uSkull;
  uniform float uFlesh;    // 0 = squelette seul, 1 = avec la silhouette de chair
  uniform float uVeil;     // opacité du voile noir du cadre (0 = vidéo intacte, 1 = noir)
  varying vec2 vUv;

  // Flou gaussien approché : 9 lectures (1-2-1) dans le niveau de mipmap adapté.
  float blurred(sampler2D t, vec2 uv, float sigmaPx, float texScale) {
    float s = max(sigmaPx * texScale, 0.5);
    float lod = log2(s);
    vec2 d = vec2(s) / (uRes * texScale);
    float c = 4.0 * textureLod(t, uv, lod).r;
    c += 2.0 * (textureLod(t, uv + vec2(d.x, 0.0), lod).r + textureLod(t, uv - vec2(d.x, 0.0), lod).r
              + textureLod(t, uv + vec2(0.0, d.y), lod).r + textureLod(t, uv - vec2(0.0, d.y), lod).r);
    c += textureLod(t, uv + d, lod).r + textureLod(t, uv - d, lod).r
       + textureLod(t, uv + vec2(d.x, -d.y), lod).r + textureLod(t, uv + vec2(-d.x, d.y), lod).r;
    return c / 16.0;
  }

  float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }

  void main() {
    vec3 video = texture2D(tVideo, vec2(1.0 - vUv.x, vUv.y)).rgb;   // miroir
    // Dans quel cadre est ce pixel ? (le dernier tracé passe devant)
    float uSize = 0.0;
    for (int i = 0; i < MAX_FRAMES; i++) {
      if (i >= uCount) break;
      vec4 r = uRects[i];
      if (all(greaterThanEqual(vUv, r.xy)) && all(lessThanEqual(vUv, r.zw))) uSize = uSizes[i];
    }
    if (uSize == 0.0 || uAlpha <= 0.0) { gl_FragColor = vec4(video, 1.0); return; }

    // 1. Chair (désactivée par défaut) : épaisse au centre, nette au bord
    float d = 0.0;
    if (uFlesh > 0.0) {
      float thick = blurred(tFlesh, vUv, uSize * 0.035, 0.5);
      float edge = blurred(tFlesh, vUv, 2.0, 0.5);
      d += uFlesh * (0.22 * thick * edge + 0.045 * edge);
    }

    // 2. Os 2D, 3. crâne 3D (somme des épaisseurs, adoucie pour ne pas saturer)
    float bones = texture2D(tBones, vUv).r;
    float skull = uSkull > 0.5 ? 0.92 * (1.0 - exp(-1.3 * texture2D(tSkull, vUv).r)) : 0.0;
    d += bones + skull;

    // 4. Halo et grain
    float halo = blurred(tBones, vUv, uSize * 0.012, 1.0);
    if (uSkull > 0.5) halo += 0.92 * (1.0 - exp(-1.3 * blurred(tSkull, vUv, uSize * 0.012, 1.0)));
    d += 0.22 * halo;
    vec2 g = floor(gl_FragCoord.xy) + floor(uTime * 24.0) * vec2(17.0, 31.0);
    float n = (hash(g) + hash(g + 7.1) + hash(g + 3.7) - 1.5) * 2.0;   // ≈ loi normale
    float grain = clamp(5.0 + 2.2 * n, 0.0, 14.0) / 255.0;

    // Fond : la vidéo derrière un voile noir (on la devine). Os : la couleur de la palette,
    // de plus en plus opaque à mesure que la densité monte.
    vec3 xray = texture2D(tLut, vec2((clamp(d + grain, 0.0, 1.0) * 255.0 + 0.5) / 256.0, 0.5)).rgb;
    vec3 veiled = video * (1.0 - uVeil) + grain * 0.6;
    float bone = smoothstep(0.04, 0.34, d); // seul l os assez dense devient opaque
    vec3 inside = mix(veiled, xray, bone);
    gl_FragColor = vec4(mix(video, inside, uAlpha), 1.0);
  }`;

/** Palette : des points [position 0–255, [r, g, b]] → texture 256 × 1. */
function lutTexture(stops) {
  const data = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    let k = 0;
    while (k < stops.length - 2 && stops[k + 1][0] < i) k++;
    const [p0, c0] = stops[k];
    const [p1, c1] = stops[k + 1];
    const t = Math.min(Math.max((i - p0) / Math.max(p1 - p0, 1), 0), 1);
    for (let c = 0; c < 3; c++) data[i * 4 + c] = Math.round(c0[c] + (c1[c] - c0[c]) * t);
    data[i * 4 + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, 256, 1);
  tex.magFilter = tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

export class XrayGL {
  constructor(canvas, palettes) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(1);
    this.renderer.autoClear = false;
    this.luts = Object.fromEntries(Object.entries(palettes).map(([k, v]) => [k, lutTexture(v)]));
    this.camera = new THREE.OrthographicCamera(0, 1, 1, 0, -5000, 5000);
    this.quadCam = new THREE.Camera();
    this.uniforms = {
      tVideo: { value: null }, tFlesh: { value: null }, tBones: { value: null },
      tSkull: { value: null }, tLut: { value: this.luts.bleu },
      uRects: { value: Array.from({ length: 8 }, () => new THREE.Vector4()) },
      uSizes: { value: new Array(8).fill(0) }, uCount: { value: 0 },
      uRes: { value: new THREE.Vector2() },
      uAlpha: { value: 0 }, uTime: { value: 0 }, uSkull: { value: 0 },
      uFlesh: { value: 0 }, uVeil: { value: 0.62 },
    };
    this.quad = new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      new THREE.ShaderMaterial({ vertexShader: QUAD_VERT, fragmentShader: COMPOSITE, uniforms: this.uniforms }),
    );
    this.quadScene = new THREE.Scene();
    this.quadScene.add(this.quad);
  }

  /** À appeler quand la taille de la vidéo est connue. */
  setup(video, W, H) {
    this.W = W;
    this.H = H;
    this.renderer.setSize(W, H, false);
    this.camera.right = W;
    this.camera.top = H;
    this.camera.updateProjectionMatrix();
    this.uniforms.uRes.value.set(W, H);

    const video_ = new THREE.VideoTexture(video);
    video_.minFilter = video_.magFilter = THREE.LinearFilter;
    video_.generateMipmaps = false;
    this.uniforms.tVideo.value = video_;

    // La chair est floutée de toute façon : la moitié de la résolution suffit.
    this.flesh = new OffscreenCanvas(Math.round(W / 2), Math.round(H / 2));
    this.fleshCtx = this.flesh.getContext("2d", { willReadFrequently: false });
    this.bones = new OffscreenCanvas(W, H);
    this.bonesCtx = this.bones.getContext("2d");
    this.bonesCtx.imageSmoothingQuality = "high";
    const tex = (c) => {
      const t = new THREE.CanvasTexture(c);
      t.minFilter = THREE.LinearMipmapLinearFilter;
      t.magFilter = THREE.LinearFilter;
      return t;
    };
    this.fleshTex = tex(this.flesh);
    this.bonesTex = tex(this.bones);
    this.uniforms.tFlesh.value = this.fleshTex;
    this.uniforms.tBones.value = this.bonesTex;

    this.skullRT?.dispose();
    this.skullRT = new THREE.WebGLRenderTarget(W, H, {
      type: THREE.HalfFloatType, // pour additionner les épaisseurs sans saturer
      generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
    });
    this.uniforms.tSkull.value = this.skullRT.texture;
  }

  /** Dessine les os 2D (liste de { name, A, gain }) en additionnant leurs densités. */
  drawBones(draws, sprites) {
    const ctx = this.bonesCtx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = "source-over";
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, this.W, this.H);
    ctx.globalCompositeOperation = "lighter"; // addition, comme cv2.add
    for (const { name, A, gain } of draws) {
      const s = sprites[name];
      if (!s) continue;
      // sprite (pixels) → mm : x = x0 + i / res ; puis mm → écran avec A
      const r = s.res;
      const [[a, c, e], [b, d, f]] = A;
      ctx.setTransform(a / r, b / r, c / r, d / r, a * s.x0 + c * s.y0 + e, b * s.x0 + d * s.y0 + f);
      ctx.globalAlpha = Math.min(gain, 1);
      ctx.drawImage(s.img, 0, 0);
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    this.bonesTex.needsUpdate = true;
  }

  /** mask : ImageData du corps (déjà à la taille de this.flesh) ou null ; puis les mains. */
  drawFlesh(mask, drawHands) {
    const ctx = this.fleshCtx;
    if (mask) ctx.putImageData(mask, 0, 0);
    else {
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, this.flesh.width, this.flesh.height);
    }
    drawHands(ctx, 0.5);
    this.fleshTex.needsUpdate = true;
  }

  /** rects : liste de cadres [x0, y0, x1, y1] en pixels (8 au plus). */
  render({ rects, alpha, palette, scene3d, has3d, time, flesh = 0, veil = 0.62 }) {
    const u = this.uniforms;
    const r = this.renderer;
    if (has3d) {
      r.setRenderTarget(this.skullRT);
      r.setClearColor(0x000000, 0);
      r.clear();
      r.render(scene3d, this.camera);
    }
    r.setRenderTarget(null);
    u.uSkull.value = has3d ? 1 : 0;
    const list = rects.slice(-8);
    list.forEach(([x0, y0, x1, y1], i) => {
      u.uRects.value[i].set(x0 / this.W, 1 - y1 / this.H, x1 / this.W, 1 - y0 / this.H);
      u.uSizes.value[i] = Math.max(x1 - x0, y1 - y0, 1);
    });
    u.uCount.value = list.length;
    u.uAlpha.value = list.length ? alpha : 0;
    u.uFlesh.value = flesh;
    u.uVeil.value = veil;
    u.uTime.value = time;
    u.tLut.value = this.luts[palette] || this.luts.bleu;
    r.render(this.quadScene, this.quadCam);
  }
}
