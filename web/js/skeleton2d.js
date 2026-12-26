// Placement des os 2D (l'atlas dessiné en Python), traduit de xray/render.py.
//
// Chaque os est une image en millimètres. « Poser » un os, c'est calculer une matrice
// affine A (2×3) qui envoie ses millimètres vers les pixels de l'écran :
//     pixel = A · [x_mm, y_mm, 1]
// Le rendu WebGL dessine ensuite chaque image avec sa matrice, en additionnant les
// densités, exactement comme cv2.add en Python.

const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];

const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
const mul = (a, k) => [a[0] * k, a[1] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
const norm = (a) => Math.hypot(a[0], a[1]);
const unit = (a) => mul(a, 1 / (norm(a) + 1e-6));
const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
const neg = (a) => [-a[0], -a[1]];
const sign = (v) => (v > 0 ? 1 : v < 0 ? -1 : 0);
const mid = (a, b) => lerp(a, b, 0.5);

export class Skeleton2D {
  constructor(meta) {
    this.lengths = meta.lengths;
    this.defaultHand = meta.defaultHand;
  }

  /**
   * hands : liste de mains, 21 points [x, y] en pixels.
   * body  : { points: 33 × [x, y], visibility: 33, inside(x, y) } ou null.
   * skull3d : true si le crâne 3D est affiché (on ne dessine pas le crâne 2D).
   * Renvoie { draws: [{ name, A, gain }], fleshHands: [points…], skullBase }.
   */
  build(hands, body, { skull3d = false, skull3dBase = null, hands3d = false } = {}) {
    this.draws = [];
    this.skull3d = skull3d;
    this.hands3d = hands3d; // mains 3D affichées : on ne dessine que l'avant-bras en 2D
    this.skull3dBase = skull3dBase;
    let rest = hands;
    let skullBase = null;
    if (body) {
      const r = this._body(body, hands);
      rest = r.rest;
      skullBase = r.skullBase;
    }
    for (const P of rest) this._hand(P, null);
    return { draws: this.draws, skullBase };
  }

  _paste(name, A, gain = 1) {
    if (!A.flat().every(Number.isFinite)) return;
    this.draws.push({ name, A, gain });
  }

  /** A envoie (mm) → (px) : colonnes = axe x de l'os, axe y de l'os, origine. */
  _paste3(name, cx, cy, origin, gain = 1) {
    this._paste(name, [[cx[0], cy[0], origin[0]], [cx[1], cy[1], origin[1]]], gain);
  }

  /** Étire l'os `name` de a à b. Sa largeur suit pxmm, pas sa longueur. */
  _bone(name, a, b, pxmm, side = 1, gap = 0, gain = 1) {
    const a2 = lerp(a, b, gap);
    const b2 = lerp(a, b, 1 - gap);
    const d = sub(b2, a2);
    const n = norm(d);
    if (n < 2) return;
    const across = mul([d[1], -d[0]], (pxmm * side) / n);
    this._paste3(name, across, mul(d, 1 / this.lengths[name]), a2, gain);
  }

  _hand(P, elbow, fingers = !this.hands3d) {
    let s = norm(sub(P[9], P[0]));
    s = Math.max(s, norm(sub(P[5], P[17])) * 1.25);
    if (s < 8) return;
    const mm = s / 95; // poignet → base du majeur ≈ 95 mm

    const fwd = unit(sub(P[9], P[0]));
    if (!elbow) elbow = sub(P[0], mul(fwd, 255 * mm));
    const axis = unit(sub(elbow, P[0]));
    let perp = [-axis[1], axis[0]];
    if (dot(perp, sub(P[5], P[17])) < 0) perp = neg(perp); // vers le pouce
    const wrist = add(P[0], mul(axis, 6 * mm));
    this._bone("radius", sub(add(elbow, mul(perp, 11 * mm)), mul(axis, 14 * mm)), add(wrist, mul(perp, 11 * mm)), mm);
    this._bone("ulna", sub(sub(elbow, mul(perp, 9 * mm)), mul(axis, 2 * mm)), sub(wrist, mul(perp, 15 * mm)), mm);
    if (!fingers) return;

    let across = mul(sub(P[5], P[17]), 1 / 62);
    if (norm(across) < 0.35 * mm) across = mul(perp, 0.35 * mm);
    this._paste3("carpus", across, mul(sub(P[9], P[0]), 1 / 95), P[0]);

    this._bone("metacarpal", lerp(P[1], P[0], 0.12), P[2], mm * 1.1, 1, 0.03);
    this._bone("phalanx", P[2], P[3], mm * 1.05, 1, 0.045);
    this._bone("tip", P[3], P[4], mm * 1.2, 1, 0.05);
    const roots = { 5: 17, 9: 5, 13: -7, 17: -17 };
    [1.0, 1.05, 1.0, 0.88].forEach((w, k) => {
      const f = FINGERS[k + 1];
      const root = add(add(P[0], mul(across, roots[f[0]])), mul(sub(P[f[0]], P[0]), 0.3));
      this._bone("metacarpal", root, P[f[0]], mm * w, 1, 0.02);
      this._bone("phalanx", P[f[0]], P[f[1]], mm * w, 1, 0.045);
      this._bone("phalanx", P[f[1]], P[f[2]], mm * w * 0.86, 1, 0.055);
      this._bone("tip", P[f[2]], P[f[3]], mm * w, 1, 0.06);
    });
  }

  _defaultHand(wrist, direction, across, mm) {
    const d = unit(direction);
    let side = [-d[1], d[0]];
    if (dot(side, across) < 0) side = neg(side);
    const s = 95 * mm;
    return this.defaultHand.map(([hx, hy]) => sub(add(wrist, mul(side, hx * s)), mul(d, hy * s)));
  }

  /** Crâne 2D posé sur le visage ; renvoie la base du crâne (départ du cou). */
  _skull(P, V) {
    if (V[0] < 0.5) return null;
    const eyes = mid(P[2], P[5]);
    const mouth = mid(P[9], P[10]);
    const ears = mid(P[7], P[8]);
    const earD = norm(sub(P[7], P[8]));
    const faceD = norm(sub(mouth, eyes));
    const mm = Math.max(earD / 138, faceD / 70);
    if (mm < 0.02) return null;
    let x = unit(earD > 0.5 * 138 * mm ? sub(P[7], P[8]) : sub(P[2], P[5]));
    let y = [-x[1], x[0]];
    if (dot(y, sub(mouth, eyes)) < 0) y = neg(y);
    if (x[0] * y[1] - x[1] * y[0] < 0) x = neg(x);
    let c = lerp(ears, eyes, 0.35);
    c = add(c, mul(y, dot(sub(eyes, c), y)));
    const squash = Math.min(Math.max(earD / (138 * mm), 0.82), 1);
    if (!this.skull3d) this._paste3("skull", mul(x, mm * squash), mul(y, mm), c);
    return add(c, mul(y, 62 * mm));
  }

  _body(body, hands) {
    const P = body.points;
    const V = body.visibility;
    const ok = (...ids) => ids.every((i) => V[i] > 0.5);
    let left = hands.slice();
    const pose2dBase = () => this._skull(P, V);
    if (!(V[11] > 0.3 && V[12] > 0.3)) {
      return { rest: left, skullBase: pose2dBase() };
    }

    const midS = mid(P[11], P[12]);
    const width = norm(sub(P[11], P[12]));
    const head = mid(P[7], P[8]);
    let hip;
    if (ok(23, 24)) {
      hip = mid(P[23], P[24]);
    } else {
      // Hanches hors champ : on les estime depuis les épaules et la tête
      const sh = sub(P[11], P[12]);
      let down = [-sh[1], sh[0]];
      if (down[1] <= 0) down = neg(down);
      hip = add(midS, mul(unit(down), Math.max(width * 1.39, norm(sub(head, midS)) * 1.9)));
    }
    const spine = sub(hip, midS);
    const length = norm(spine);
    if (length < 20) return { rest: left, skullBase: null };
    const spineU = mul(spine, 1 / length);
    const mm = Math.max(length / 500, (width / 360) * 0.8);

    let across = sub(P[11], P[12]);
    if (across[0] * spineU[1] - across[1] * spineU[0] < 0) across = neg(across);
    const minW = 0.45 * 360 * mm;
    if (width < minW) across = mul([spineU[1], -spineU[0]], minW);
    const tx = mul(across, 1 / 360);
    const ty = mul(spine, 1 / 500);
    const at = (x, y) => add(add(mul(tx, x), mul(ty, y)), midS);

    this._paste3("torso", tx, ty, midS);
    let skullBase = pose2dBase();
    if (this.skull3d && this.skull3dBase) skullBase = this.skull3dBase;

    // Cou : 6 vertèbres entre la base du crâne et la première dorsale
    if (skullBase) {
      const bottom = at(0, -52);
      const d = sub(bottom, skullBase);
      if (dot(d, spineU) > 0) {
        const n = norm(d) + 1e-6;
        const cx = mul([d[1], -d[0]], mm / n);
        const cy = mul(d, Math.max(n / 6 / 14.5, 0.3 * mm) / n);
        for (let i = 0; i < 6; i++) this._paste3("neck", cx, cy, lerp(skullBase, bottom, (i + 0.4) / 6), 0.85);
      }
    }

    for (const [sh, el, wr, pk, ix] of [[11, 13, 15, 17, 19], [12, 14, 16, 18, 20]]) {
      if (!ok(sh, el)) continue;
      const out = sign(dot(sub(P[sh], midS), across)) || 1;
      this._bone("humerus", sub(P[sh], mul(spineU, 20 * mm)), P[el], mm, out);
      if (!ok(wr) && !left.length) continue;
      // à ce poignet correspond la main détectée la plus proche
      let near = null;
      let best = Infinity;
      for (const h of left) {
        const dd = norm(sub(h[0], P[wr]));
        if (dd < best) { best = dd; near = h; }
      }
      if (near && best < 130 * mm) {
        left = left.filter((h) => h !== near);
        this._hand(near, P[el]);
      } else if (V[wr] > 0.6 && body.inside(P[pk]) && body.inside(P[ix])) {
        let tip = sub(mid(P[pk], P[ix]), P[wr]);
        if (norm(tip) < 1) tip = sub(P[wr], P[el]);
        this._hand(this._defaultHand(P[wr], tip, sub(P[ix], P[pk]), mm), P[el], true); // main estimée : pas de 3D
      }
    }

    for (const [hp, kn, an, he, toe, x] of [[23, 25, 27, 29, 31, 92], [24, 26, 28, 30, 32, -92]]) {
      if (!ok(hp, kn)) continue;
      const out = sign(dot(sub(P[hp], hip), across)) || 1;
      const socket = at(Math.abs(x) * out, 500);
      // la tête du fémur est décalée vers l'intérieur par rapport à l'os
      const top = add(add(socket, mul(unit(across), out * 55 * mm)), mul(spineU, 10 * mm));
      this._bone("femur", top, P[kn], mm, -out, 0.005);
      if (!ok(an)) continue;
      const ax = sub(P[an], P[kn]);
      let perp = mul([ax[1], -ax[0]], 1 / (norm(ax) + 1e-6));
      if (dot(perp, across) * out <= 0) perp = neg(perp);
      this._bone("tibia", sub(P[kn], mul(perp, 5 * mm)), sub(P[an], mul(perp, 6 * mm)), mm, 1, 0.02);
      this._bone("fibula", add(lerp(P[kn], P[an], 0.06), mul(perp, 30 * mm)), add(P[an], mul(perp, 20 * mm)), mm);
      if (ok(he, toe)) {
        const fx = sub(P[toe], P[he]);
        const n = norm(fx);
        if (n > 5) {
          let dn = [-fx[1] / n, fx[0] / n];
          if (dot(dn, ax) <= 0) dn = neg(dn);
          this._paste3("foot", mul(fx, Math.max(n / 210, 0.45 * mm) / n), mul(dn, mm), add(P[an], mul(dn, 14 * mm)));
        }
      }
    }
    return { rest: left, skullBase };
  }
}

/** Chair de la main dessinée à la main (le masque du corps perd souvent les doigts). */
export function drawHandFlesh(ctx, P, forearm, k = 1) {
  const s = Math.max(norm(sub(P[9], P[0])), norm(sub(P[5], P[17])) * 1.25);
  if (s < 8) return;
  const Q = P.map((p) => [p[0] * k, p[1] * k]);
  ctx.fillStyle = ctx.strokeStyle = "#fff";
  ctx.lineCap = ctx.lineJoin = "round";
  const hull = convexHull([0, 1, 2, 5, 9, 13, 17].map((i) => Q[i]));
  ctx.beginPath();
  hull.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  ctx.fill();
  const line = (pts, w) => {
    ctx.lineWidth = Math.max(1, w * k);
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
    ctx.stroke();
  };
  FINGERS.forEach((f, i) => line(f.map((j) => Q[j]), s * [0.27, 0.23, 0.23, 0.22, 0.19][i]));
  line([Q[0], Q[2]], s * 0.3);
  if (forearm) {
    const end = add(P[0], mul(unit(sub(P[0], P[9])), s * 2.8));
    line([Q[0], [end[0] * k, end[1] * k]], s * 0.62);
  }
}

function convexHull(points) {
  const p = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
    lower.push(q);
  }
  const upper = [];
  for (const q of p.reverse()) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
    upper.push(q);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}
