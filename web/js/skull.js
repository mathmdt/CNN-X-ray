// Le crâne 3D (Visible Human Male, NIH 3D, CC BY), posé sur ton visage.
//
// Le Face Landmarker de MediaPipe donne une « matrice de transformation faciale » :
// la rotation et la position de ta tête dans l'espace caméra (en cm). On en garde la
// rotation, et on cale la position et l'échelle sur deux points du visage
// (168 = entre les yeux, 152 = menton), ce qui reste juste même si la caméra est
// mal calibrée.
//
// Rendu radio : une radio additionne la matière traversée par chaque rayon. Un os est
// une coque : un rayon qui la frôle (bord) traverse beaucoup plus d'os qu'un rayon
// qui la traverse de face. On approche ça par  épaisseur / |n · v|  (n = normale,
// v = direction de vue), additionné pour toutes les surfaces, sans test de profondeur.

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OneEuro } from "./filters.js";

// Tissus mous : la peau est un peu devant l'os (entre les yeux) et sous le menton.
const SKIN_NASION = new THREE.Vector3(0, 0, 0.6);
const SKIN_MENTON_OFFSET = new THREE.Vector3(0, -0.9, 0.5);

const VERT = /* glsl */ `
  varying vec3 vN;
  void main() {
    vN = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }`;
const FRAG = /* glsl */ `
  uniform float gain;
  varying vec3 vN;
  void main() {
    float facing = abs(normalize(vN).z);       // 1 de face, 0 au bord
    float d = gain / max(facing, 0.2);         // plus d'os traversé au bord
    gl_FragColor = vec4(d, d, d, 1.0);
  }`;

const material = (gain) =>
  new THREE.ShaderMaterial({
    vertexShader: VERT,
    fragmentShader: FRAG,
    uniforms: { gain: { value: gain } },
    side: THREE.DoubleSide,
    depthTest: false,
    depthWrite: false,
    transparent: true,
    blending: THREE.CustomBlending,
    blendSrc: THREE.OneFactor,
    blendDst: THREE.OneFactor, // addition pure, comme une radio
  });

export class Skull3D {
  static async load(base = "assets/") {
    const [gltf, meta] = await Promise.all([
      new GLTFLoader().loadAsync(base + "skull.glb"),
      fetch(base + "skull.json").then((r) => r.json()),
    ]);
    return new Skull3D(gltf, meta);
  }

  constructor(gltf, meta) {
    this.meta = meta;
    const src = gltf.scene.getObjectByProperty("type", "Mesh");
    const geom = src.geometry;
    // Un groupe par type de tissu : l'émail des dents est bien plus dense que l'os.
    geom.clearGroups();
    for (const b of meta.bones) geom.addGroup(b.start, b.count, /teeth/i.test(b.name) ? 1 : 0);
    this.materials = [material(0.04), material(0.085)];
    this.mesh = new THREE.Mesh(geom, this.materials);
    this.mesh.scale.x = -1; // l'image est en miroir, le crâne aussi
    this.group = new THREE.Group();
    this.group.add(this.mesh);
    this.group.matrixAutoUpdate = false;
    this.scene = new THREE.Scene();
    this.scene.add(this.group);

    const m = meta.menton;
    this.skinMenton = new THREE.Vector3(m[0], m[1], m[2]).add(SKIN_MENTON_OFFSET);
    this.faceLength = this.skinMenton.distanceTo(SKIN_NASION);
    this.baseLocal = new THREE.Vector3(...meta.base).multiply(new THREE.Vector3(-1, 1, 1));

    this.fPos = new OneEuro({ minCutoff: 1.2, beta: 0.004 });
    this.fScale = new OneEuro({ minCutoff: 0.8, beta: 0.0 });
    this.fRot = new OneEuro({ minCutoff: 1.0, beta: 0.4 });
    this.quat = new THREE.Quaternion();
    this.visible = false;
    this.lost = 0;
    this.euler = new THREE.Euler();
    this._m = new THREE.Matrix4();
    this._q = new THREE.Quaternion();
    this._v = new THREE.Vector3();
    this._s = new THREE.Vector3();
  }

  /**
   * face : résultat du Face Landmarker (ou null). W, H : taille de l'image.
   * t : secondes. Met à jour la pose du crâne dans l'espace écran (pixels, y vers le haut).
   */
  update(face, W, H, t) {
    const lm = face?.faceLandmarks?.[0];
    const mat = face?.facialTransformationMatrixes?.[0];
    if (!lm || !mat) {
      if (++this.lost > 6) {
        this.visible = false;
        this.fPos.reset();
        this.fScale.reset();
        this.fRot.reset();
      }
      return;
    }
    this.lost = 0;

    // Rotation de la tête (image d'origine), puis passage en miroir :
    // R' = M R M avec M = diag(-1, 1, 1)  ⇔  quaternion (x, -y, -z, w).
    this._m.fromArray(mat.data).decompose(this._v, this._q, this._s);
    this.euler.setFromQuaternion(this._q, "YXZ");
    const q = new THREE.Quaternion(this._q.x, -this._q.y, -this._q.z, this._q.w);
    // Lissage : on filtre le quaternion (en gardant le même hémisphère), puis on renormalise.
    if (this.visible && q.dot(this.quat) < 0) q.set(-q.x, -q.y, -q.z, -q.w);
    const fq = this.fRot.filter([q.x, q.y, q.z, q.w], t);
    this.quat.set(fq[0], fq[1], fq[2], fq[3]).normalize();

    // Échelle (pixels par cm) : distance 3D entre le haut du nez et le menton.
    const a = lm[168];
    const b = lm[152];
    const dist = Math.hypot((a.x - b.x) * W, (a.y - b.y) * H, (a.z - b.z) * W);
    const s = this.fScale.filter(dist / this.faceLength, t);

    // Position : le point de peau entre les yeux tombe sur le point 168 (écran, y vers le haut).
    const p = this.fPos.filter([(1 - a.x) * W, (1 - a.y) * H], t);
    const offset = SKIN_NASION.clone().multiply(new THREE.Vector3(-1, 1, 1)).applyQuaternion(this.quat).multiplyScalar(s);
    const pos = new THREE.Vector3(p[0] - offset.x, p[1] - offset.y, 0);
    this.group.matrix.compose(pos, this.quat, new THREE.Vector3(s, s, s));
    this.group.matrixWorldNeedsUpdate = true;
    this.scale = s;
    this.visible = true;
  }

  /** Base du crâne à l'écran (pixels, y vers le bas) : là où le cou commence. */
  basePx(H) {
    const v = this.baseLocal.clone().applyMatrix4(this.group.matrix);
    return [v.x, H - v.y];
  }

  /** Centre approximatif de la tête à l'écran (pixels, y vers le bas). */
  centerPx(H) {
    const v = new THREE.Vector3(0, -3, -9).applyMatrix4(this.group.matrix);
    return [v.x, H - v.y];
  }

  /** Lacet, tangage, roulis en degrés, pour l'affichage. */
  angles() {
    const d = 180 / Math.PI;
    return { yaw: -this.euler.y * d, pitch: this.euler.x * d, roll: -this.euler.z * d };
  }
}
