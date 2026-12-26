// Les cadres X-ray, que tu crées et manipules avec tes mains (ou la souris).
//
//   - deux pinces (pouce + index de chaque main) : un NOUVEAU cadre, dont les deux
//     pinces sont les coins opposés ; tu relâches : il reste figé ;
//   - une pince d'une main sur un cadre (il passe alors devant les autres) :
//       · sur un coin  → tu redimensionnes depuis ce coin (le coin opposé ne bouge pas),
//       · sur un bord  → tu étires ce côté,
//       · à l'intérieur → tu le déplaces ; lâché à moitié hors de l'image, il est supprimé ;
//   - à la souris : glisser dans le vide = nouveau cadre, double-clic = supprimer.
//
// Pour que ce soit maniable :
//   - la pince a une hystérésis (seuil pour fermer < seuil pour ouvrir) : pas de clignotement ;
//   - le point de pince est lissé (filtre One Euro) : les cadres ne tremblent pas ;
//   - une main perdue quelques images garde sa pince un court instant ;
//   - la zone de prise déborde autour du cadre : pas besoin de viser au pixel près.

import { OneEuro } from "./filters.js";

const PINCH_ON = 0.3;      // distance pouce–index, en « tailles de main » (poignet → majeur)
const PINCH_OFF = 0.46;
const GRACE = 0.18;        // secondes pendant lesquelles une main perdue garde sa pince
const RELEASE = 0.08;      // une pince doit rester ouverte ce temps-là pour compter comme lâchée
const MIN_SIZE = 60;       // pixels
export const MAX_FRAMES = 8;

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);

export class PinchFrame {
  constructor(width, height) {
    this.w = width;
    this.h = height;
    this.rects = [];           // cadres [x0, y0, x1, y1] en pixels ; le dernier est devant
    this.state = "idle";       // idle | drawing | frozen | moving | resizing (cadre de devant)
    this.tracks = new Map();   // main → { pinch, p, seen, openSince, filter, stale }
    this.grab = null;          // prise en cours (une main ou la souris)
    this.hover = null;         // ce qui serait saisi, pour l'affichage
    this.pinches = [];
    this.pinching = new Map(); // main → pince (pour le HUD)
  }

  /** Le cadre de devant (le dernier tracé ou touché), ou null. */
  get rect() {
    return this.rects.at(-1) ?? null;
  }

  get margin() {
    // zone de prise : 6 % de la diagonale de l'image, au moins 28 px
    return Math.max(28, 0.06 * Math.hypot(this.w, this.h));
  }

  /** Le cadre de devant est-il lâché assez loin pour être supprimé ? */
  get leaving() {
    const r = this.rect;
    if (!r || this.state !== "moving") return false;
    const cx = (r[0] + r[2]) / 2, cy = (r[1] + r[3]) / 2;
    return cx < 0 || cx > this.w || cy < 0 || cy > this.h;
  }

  /** hands : [{ key, points: 21 × [x, y] }] en pixels ; t en secondes. */
  update(hands, t = performance.now() / 1000) {
    this._track(hands, t);
    const pinches = [...this.tracks.entries()].filter(([, s]) => s.pinch).map(([key, s]) => ({ key, p: s.p, stale: s.stale }));
    this.pinches = pinches;
    this.pinching = new Map([...this.tracks].map(([k, s]) => [k, s.pinch]));
    if (this.grab?.mouse) return; // la souris a la main

    // Deux pinces : on trace un nouveau cadre (il suit les deux points)
    if (pinches.length >= 2) {
      const [a, b] = pinches;
      const r = this._clampRect([Math.min(a.p[0], b.p[0]), Math.min(a.p[1], b.p[1]),
                                 Math.max(a.p[0], b.p[0]), Math.max(a.p[1], b.p[1])]);
      if (this.state !== "drawing") this._add(r);
      else this.rects[this.rects.length - 1] = r;
      this.state = "drawing";
      this.grab = null;
      this.hover = null;
      return;
    }
    if (this.state === "drawing") {
      this._finish();
      for (const p of pinches) this.tracks.get(p.key).stale = true; // cette pince a servi à tracer
      return;
    }

    // Une pince : saisir / déplacer / redimensionner
    const fresh = pinches.filter((p) => !p.stale);
    if (this.grab && !fresh.some((p) => p.key === this.grab.key)) this._release();
    if (!this.grab && fresh.length === 1 && this.rects.length) {
      const g = this._grabAt(fresh[0].p);
      if (g) this.grab = { ...this._front(g), key: fresh[0].key };
    }
    if (this.grab) {
      this._drag(fresh.find((p) => p.key === this.grab.key).p);
      this.hover = this.grab;
      return;
    }
    // Survol : ce que saisirait une main ouverte
    if (!this.tracks.size) return; // pas de main : on garde le survol de la souris
    this.hover = null;
    for (const [, s] of this.tracks) {
      const g = !s.pinch && this._grabAt(s.p);
      if (g) this.hover = g;
    }
  }

  // ---------- souris / doigt sur l'écran ----------

  pointerDown(p) {
    const g = this._grabAt(p, 0.5);
    if (g) this.grab = { ...this._front(g), mouse: true };
    else this.grab = { kind: "draw", start: p, mouse: true, added: false };
  }

  pointerMove(p) {
    if (!this.grab?.mouse) {
      this.hover = this._grabAt(p, 0.5);
      return;
    }
    if (this.grab.kind === "draw") {
      const s = this.grab.start;
      if (!this.grab.added && dist(s, p) < 6) return; // pas encore un tracé
      const r = this._clampRect([Math.min(s[0], p[0]), Math.min(s[1], p[1]), Math.max(s[0], p[0]), Math.max(s[1], p[1])]);
      if (!this.grab.added) {
        this._add(r);
        this.grab.added = true;
      } else this.rects[this.rects.length - 1] = r;
      this.state = "drawing";
    } else this._drag(p);
  }

  pointerUp() {
    if (!this.grab?.mouse) return;
    if (this.grab.kind === "draw") {
      if (this.grab.added) this._finish();
    } else this._release();
    this.grab = null;
  }

  /** Supprime le cadre sous p (double-clic). */
  removeAt(p) {
    const g = this._grabAt(p, 0.5);
    if (g) this.rects.splice(g.index, 1);
    this._settle();
  }

  /** Supprime le cadre de devant. */
  removeLast() {
    this.rects.pop();
    this._settle();
  }

  clear() {
    this.rects = [];
    this._settle();
  }

  get busy() {
    return this.pinches.length > 0 || !!this.grab;
  }

  // ---------- interne ----------

  _add(r) {
    this.rects.push(r);
    if (this.rects.length > MAX_FRAMES) this.rects.shift(); // le plus ancien disparaît
  }

  _finish() {
    const [x0, y0, x1, y1] = this.rect;
    if (x1 - x0 < MIN_SIZE || y1 - y0 < MIN_SIZE) this.rects.pop(); // trop petit : raté
    this._settle();
  }

  _settle() {
    this.state = this.rects.length ? "frozen" : "idle";
    this.grab = null;
    this.hover = null;
  }

  /** Passe le cadre saisi devant les autres ; la prise vise alors le dernier cadre. */
  _front(g) {
    const [r] = this.rects.splice(g.index, 1);
    this.rects.push(r);
    return { ...g, index: this.rects.length - 1 };
  }

  _track(hands, t) {
    const seen = new Set();
    for (const h of hands) {
      const P = h.points;
      const size = Math.max(dist(P[0], P[9]), 1);
      const d = dist(P[4], P[8]) / size;
      let s = this.tracks.get(h.key);
      if (!s) {
        s = { pinch: false, openSince: null, filter: new OneEuro({ minCutoff: 1.4, beta: 0.012 }), stale: false };
        this.tracks.set(h.key, s);
      }
      const raw = [(P[4][0] + P[8][0]) / 2, (P[4][1] + P[8][1]) / 2];
      // saut énorme (main confondue avec l'autre, retour après une perte) : on ne lisse pas
      if (s.p && dist(s.p, raw) > 0.12 * Math.hypot(this.w, this.h)) s.filter.reset();
      s.p = s.filter.filter(raw, t);
      s.seen = t;
      if (!s.pinch && d < PINCH_ON) {
        s.pinch = true;
        s.openSince = null;
      } else if (s.pinch && d > PINCH_OFF) {
        // on ne lâche qu'après RELEASE secondes ouverte : un faux « lâcher » d'une image est ignoré
        s.openSince ??= t;
        if (t - s.openSince >= RELEASE) s.pinch = false;
      } else if (s.pinch) s.openSince = null;
      if (!s.pinch) s.stale = false;
      seen.add(h.key);
    }
    for (const [k, s] of this.tracks) {
      if (!seen.has(k) && t - s.seen > GRACE) this.tracks.delete(k); // perdue trop longtemps
    }
  }

  /** Que saisit-on au point p ? coin, bord, intérieur (du cadre le plus en avant), ou rien. */
  _grabAt(p, k = 1) {
    for (let i = this.rects.length - 1; i >= 0; i--) {
      const g = this._grabRect(this.rects[i], p, k);
      if (g) return { ...g, index: i };
    }
    return null;
  }

  _grabRect(rect, p, k) {
    const [x0, y0, x1, y1] = rect;
    // marge réduite si le cadre est petit, pour qu'on puisse encore le déplacer
    const mc = Math.min(this.margin * k, (x1 - x0) / 3, (y1 - y0) / 3);
    if (!(p[0] > x0 - mc && p[0] < x1 + mc && p[1] > y0 - mc && p[1] < y1 + mc)) return null;
    const nearX0 = Math.abs(p[0] - x0) < mc, nearX1 = Math.abs(p[0] - x1) < mc;
    const nearY0 = Math.abs(p[1] - y0) < mc, nearY1 = Math.abs(p[1] - y1) < mc;
    const ix = nearX0 ? 0 : nearX1 ? 2 : null; // indices du rect à modifier
    const iy = nearY0 ? 1 : nearY1 ? 3 : null;
    const base = { start: p, rect0: rect.slice() };
    if (ix !== null && iy !== null) return { ...base, kind: "corner", ix, iy };
    if (ix !== null || iy !== null) return { ...base, kind: "edge", ix, iy };
    if (p[0] > x0 && p[0] < x1 && p[1] > y0 && p[1] < y1) return { ...base, kind: "move" };
    return null;
  }

  _drag(p) {
    const g = this.grab;
    const dx = p[0] - g.start[0];
    const dy = p[1] - g.start[1];
    const r = g.rect0.slice();
    if (g.kind === "move") {
      // on peut sortir le cadre de l'image (pour le supprimer), mais pas le perdre de vue
      const w = r[2] - r[0], h = r[3] - r[1];
      const nx = clamp(r[0] + dx, -0.85 * w, this.w - 0.15 * w);
      const ny = clamp(r[1] + dy, -0.85 * h, this.h - 0.15 * h);
      this.rects[g.index] = [nx, ny, nx + w, ny + h];
      this.state = "moving";
      return;
    }
    if (g.ix !== null) r[g.ix] += dx;
    if (g.iy !== null) r[g.iy] += dy;
    // on peut passer « à travers » le coin opposé : on remet dans l'ordre
    const out = [Math.min(r[0], r[2]), Math.min(r[1], r[3]), Math.max(r[0], r[2]), Math.max(r[1], r[3])];
    if (out[2] - out[0] < MIN_SIZE) out[g.ix === 0 ? 0 : 2] = g.ix === 0 ? out[2] - MIN_SIZE : out[0] + MIN_SIZE;
    if (out[3] - out[1] < MIN_SIZE) out[g.iy === 1 ? 1 : 3] = g.iy === 1 ? out[3] - MIN_SIZE : out[1] + MIN_SIZE;
    this.rects[g.index] = this._clampRect(out);
    this.state = "resizing";
  }

  _release() {
    if (this.leaving) this.rects.pop(); // lâché hors de l'image : supprimé
    else {
      // de retour dans l'image : on le recale entièrement dedans
      const r = this.rect;
      if (r) {
        const w = r[2] - r[0], h = r[3] - r[1];
        const nx = clamp(r[0], 0, Math.max(0, this.w - w)), ny = clamp(r[1], 0, Math.max(0, this.h - h));
        this.rects[this.rects.length - 1] = [nx, ny, nx + w, ny + h];
      }
    }
    this._settle();
  }

  _clampRect([x0, y0, x1, y1]) {
    return [clamp(x0, 0, this.w), clamp(y0, 0, this.h), clamp(x1, 0, this.w), clamp(y1, 0, this.h)];
  }
}
