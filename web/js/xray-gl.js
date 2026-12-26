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
  uniform vec4 uRect;      // cadre en coordonnées de texture : u0, v0, u1, v1
  uniform vec2 uRes;       // taille de l'image en pixels
  uniform float uAlpha, uTime, uSize, uSkull;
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
    bool inside = all(greaterThanEqual(vUv, uRect.xy)) && all(lessThanEqual(vUv, uRect.zw));
    if (!inside || uAlpha <= 0.0) { gl_FragColor = vec4(video, 1.0); return; }

    // 1. Chair : épaisse au centre (grand flou), nette au bord (petit flou)
    float thick = blurred(tFlesh, vUv, uSize * 0.035, 0.5);
    float edge = blurred(tFlesh, vUv, 2.0, 0.5);
    float d = 0.22 * thick * edge + 0.045 * edge;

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
    d += clamp(5.0 + 2.2 * n, 0.0, 14.0) / 255.0;

    vec3 xray = texture2D(tLut, vec2((clamp(d, 0.0, 1.0) * 255.0 + 0.5) / 256.0, 0.5)).rgb;
    gl_FragColor = vec4(mix(video, xray, uAlpha), 1.0);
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
      uRect: { value: new THREE.Vector4() }, uRes: { value: new THREE.Vector2() },
      uAlpha: { value: 0 }, uTime: { value: 0 }, uSize: { value: 1 }, uSkull: { value: 0 },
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

  render({ rect, alpha, palette, skull, time }) {
    const u = this.uniforms;
    const r = this.renderer;
    if (skull?.visible) {
      r.setRenderTarget(this.skullRT);
      r.setClearColor(0x000000, 0);
      r.clear();
      r.render(skull.scene, this.camera);
    }
    r.setRenderTarget(null);
    u.uSkull.value = skull?.visible ? 1 : 0;
    if (rect) {
      const [x0, y0, x1, y1] = rect;
      u.uRect.value.set(x0 / this.W, 1 - y1 / this.H, x1 / this.W, 1 - y0 / this.H);
      u.uSize.value = Math.max(x1 - x0, y1 - y0);
    }
    u.uAlpha.value = rect ? alpha : 0;
    u.uTime.value = time;
    u.tLut.value = this.luts[palette] || this.luts.bleu;
    r.render(this.quadScene, this.quadCam);
  }
}
