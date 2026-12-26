// Les os de la main en 3D (NIH 3D 3DPX-016815, CC BY), animés par les 21 points de MediaPipe.
//
// Chaque os est un solide posé entre deux articulations. Pour chaque os on construit un
// petit repère (a, d, n) :
//     d = direction de l'os (articulation de départ → articulation d'arrivée),
//     a = une direction de référence (le travers de la paume) rendue perpendiculaire à d,
//     n = a × d.
// On construit le même repère au repos (dans le modèle) et dans l'image ; la matrice qui
// envoie l'un sur l'autre pose l'os. Le long de d, on étire pour que l'os aille exactement
// jusqu'à l'articulation suivante ; en travers, on garde l'échelle globale de la main.
//
// Main droite ou gauche ? Le modèle est une seule main. Pour une main de l'autre côté,
// on utilise un repère « miroir » (n → −n) : c'est une symétrie, comme dans un miroir.

import * as THREE from "three";
import { OneEuro } from "./filters.js";

const v3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);

export class Hands3D {
  static async load(materials, base = "assets/") {
    const [meta, bin] = await Promise.all([
      fetch(base + "hand.json").then((r) => r.json()),
      fetch(base + "hand.bin").then((r) => r.arrayBuffer()),
    ]);
    return new Hands3D(meta, bin, materials);
  }

  constructor(meta, bin, materials) {
    this.meta = meta;
    const nv = meta.vertices;
    const pos = new Float32Array(bin, 0, nv * 3);
    const nor = new Float32Array(bin, nv * 12, nv * 3);
    const idx = new Uint32Array(bin, nv * 24, meta.indices);
    this.J = Object.fromEntries(Object.entries(meta.joints).map(([k, v]) => [k, v3(v)]));
    this.material = materials[0];

    // Une géométrie par os (elles partagent les mêmes tableaux, chacune sa tranche)
    this.geoms = meta.bones.map((b) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos.slice(b.vertex * 3, (b.vertex + b.vertices) * 3), 3));
      g.setAttribute("normal", new THREE.BufferAttribute(nor.slice(b.vertex * 3, (b.vertex + b.vertices) * 3), 3));
      g.setIndex(new THREE.BufferAttribute(idx.slice(b.index, b.index + b.indices), 1));
      return g;
    });

    // Repère de repos de la paume et de chaque os
    const J = this.J;
    this.rest = this._palm(J[0], J[5], J[9], J[17]);
    this.restChirality = this._chirality(J, this.rest);
    this.restBones = meta.bones.map((b) => {
      if (b.end === null) return null; // os du carpe : ils suivent la paume
      const A = b.start === null ? v3(b.prox) : J[b.start];
      return { A, ...this._boneFrame(A, J[b.end], b.name.startsWith("thumb") ? this.rest.n : this.rest.u) };
    });

    this.scene = new THREE.Group();
    this.pool = new Map(); // main suivie → { group, meshes, filter, chirality }
    this._m = new THREE.Matrix4();
    this._r = new THREE.Matrix4();
  }

  /** Repère de la paume : u = vers le pouce (17 → 5), v = poignet → majeur, n = u × v. */
  _palm(P0, P5, P9, P17) {
    const v = P9.clone().sub(P0);
    const len = v.length();
    v.divideScalar(len);
    const u = P5.clone().sub(P17);
    u.addScaledVector(v, -u.dot(v)).normalize();
    const n = new THREE.Vector3().crossVectors(u, v);
    return { o: P0, u, v, n, len };
  }

  /** +1 ou −1 : de quel côté de la paume est le pouce (les deux mains sont symétriques). */
  _chirality(J, palm) {
    const t = J[2].clone().add(J[3]).multiplyScalar(0.5).sub(palm.o);
    return Math.sign(t.dot(palm.n)) || 1;
  }

  _boneFrame(A, B, ref) {
    const d = B.clone().sub(A);
    const L = d.length();
    d.divideScalar(L || 1);
    const a = ref.clone().addScaledVector(d, -ref.dot(d));
    if (a.lengthSq() < 1e-6) a.set(1, 0, 0).addScaledVector(d, -d.x);
    a.normalize();
    const n = new THREE.Vector3().crossVectors(a, d);
    return { a, d, n, L };
  }

  /** Matrice qui envoie le repère de repos (A_r ; a, d, n) sur le repère cible. */
  _pose(out, Ar, fr, At, ft, s, mirror) {
    const sd = ft.L / (fr.L || 1);
    const nt = mirror ? ft.n.clone().negate() : ft.n;
    // cible = [s·a_t, sd·d_t, s·n_t] ; repos⁻¹ = transposée de [a_r, d_r, n_r]
    this._m.makeBasis(ft.a.clone().multiplyScalar(s), ft.d.clone().multiplyScalar(sd), nt.clone().multiplyScalar(s));
    this._r.makeBasis(fr.a, fr.d, fr.n).transpose();
    out.multiplyMatrices(this._m, this._r);
    // translation : A_r doit tomber sur A_t
    const p = Ar.clone().applyMatrix4(out);
    out.setPosition(At.x - p.x + out.elements[12], At.y - p.y + out.elements[13], At.z - p.z + out.elements[14]);
    return out;
  }

  _get(key) {
    let h = this.pool.get(key);
    if (!h) {
      const group = new THREE.Group();
      const meshes = this.geoms.map((g) => {
        const m = new THREE.Mesh(g, this.material);
        m.matrixAutoUpdate = false;
        m.frustumCulled = false;
        group.add(m);
        return m;
      });
      h = { group, meshes, filter: new OneEuro({ minCutoff: 1.6, beta: 0.01 }), chir: 0, seen: 0 };
      this.pool.set(key, h);
      this.scene.add(group);
    }
    return h;
  }

  /**
   * hands : [{ key, lm: 21 points normalisés MediaPipe (x, y, z) }].
   * Coordonnées écran : x en miroir, y vers le haut, z vers toi, en pixels.
   */
  update(hands, W, H, t) {
    const live = new Set();
    for (const { key, lm } of hands) {
      const h = this._get(key);
      live.add(key);
      // lissage des 63 coordonnées
      const flat = [];
      for (const p of lm) flat.push((1 - p.x) * W, (1 - p.y) * H, -p.z * W);
      const f = h.filter.filter(flat, t);
      const Q = Array.from({ length: 21 }, (_, i) => new THREE.Vector3(f[i * 3], f[i * 3 + 1], f[i * 3 + 2]));

      const palm = this._palm(Q[0], Q[5], Q[9], Q[17]);
      const s = palm.len / this.rest.len; // pixels par mm
      // côté du pouce, avec hystérésis pour ne pas basculer à chaque image
      const c = Q[2].clone().add(Q[3]).multiplyScalar(0.5).sub(palm.o).dot(palm.n) / palm.len;
      if (!h.chir || Math.abs(c) > 0.12) h.chir = Math.sign(c) || 1;
      const mirror = h.chir !== this.restChirality;
      const palmFrame = { a: palm.u, d: palm.v, n: palm.n, L: palm.len };
      const restPalm = { a: this.rest.u, d: this.rest.v, n: this.rest.n, L: this.rest.len };
      const palmM = this._pose(new THREE.Matrix4(), this.J[0], restPalm, Q[0], palmFrame, s, mirror);

      this.meta.bones.forEach((b, i) => {
        const mesh = h.meshes[i];
        if (b.end === null) {
          mesh.matrix.copy(palmM); // os du carpe
        } else {
          const r = this.restBones[i];
          const At = b.start === null ? r.A.clone().applyMatrix4(palmM) : Q[b.start];
          const ft = this._boneFrame(At, Q[b.end], b.name.startsWith("thumb") ? palm.n : palm.u);
          if (b.name.startsWith("thumb") && mirror) ft.a.negate(), ft.n.negate();
          this._pose(mesh.matrix, r.A, r, At, ft, s, mirror);
        }
        mesh.matrixWorldNeedsUpdate = true;
      });
      h.group.visible = true;
      h.seen = t;
    }
    for (const [key, h] of this.pool) {
      if (!live.has(key)) {
        h.group.visible = false;
        if (t - h.seen > 0.5) h.filter.reset();
      }
    }
    this.count = live.size;
  }
}
