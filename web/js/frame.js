// Le cadre X-ray, que tu crées avec tes mains.
//
//   - deux pinces (pouce + index de chaque main) : les deux pinces sont les coins
//     opposés du cadre, qui s'étire en direct ;
//   - tu relâches : le cadre reste figé ;
//   - une pince d'une seule main à l'intérieur : tu le fais glisser.
//
// La pince est détectée avec une hystérésis (seuil d'entrée plus bas que le seuil de
// sortie), sinon elle clignote quand les doigts sont à la limite.

const PINCH_ON = 0.28;   // distance pouce–index, en « tailles de main »
const PINCH_OFF = 0.42;
const MIN_SIZE = 70;     // en dessous (pixels), un cadre est considéré comme raté

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

export class PinchFrame {
  constructor(width, height) {
    this.w = width;
    this.h = height;
    this.rect = null;          // [x0, y0, x1, y1] en pixels, ou null
    this.state = "idle";       // idle | drawing | frozen | moving
    this.pinching = new Map(); // main → est-elle en train de pincer ?
    this.stale = new Set();    // pinces commencées avant le figeage : elles ne déplacent rien
    this.grab = null;
    this.pinches = [];         // pour l'affichage
  }

  /** hands : [{ key, points: [[x, y], …21] }] en pixels. */
  update(hands) {
    const pinches = [];
    const seen = new Set();
    for (const h of hands) {
      const P = h.points;
      const size = Math.max(dist(P[0], P[9]), 1);
      const d = dist(P[4], P[8]) / size;
      const was = this.pinching.get(h.key) || false;
      const now = was ? d < PINCH_OFF : d < PINCH_ON;
      this.pinching.set(h.key, now);
      seen.add(h.key);
      if (now) pinches.push({ key: h.key, p: [(P[4][0] + P[8][0]) / 2, (P[4][1] + P[8][1]) / 2] });
    }
    for (const k of [...this.pinching.keys()]) {
      if (!seen.has(k)) this.pinching.delete(k);
    }
    for (const k of [...this.stale]) {
      if (!this.pinching.get(k)) this.stale.delete(k); // main relâchée : elle pourra déplacer
    }
    this.pinches = pinches;

    if (pinches.length >= 2) {
      // Tracer : le cadre suit les deux pinces
      const [a, b] = pinches;
      this.rect = this._clamp([Math.min(a.p[0], b.p[0]), Math.min(a.p[1], b.p[1]),
                               Math.max(a.p[0], b.p[0]), Math.max(a.p[1], b.p[1])]);
      this.state = "drawing";
      this.grab = null;
      return;
    }
    if (this.state === "drawing") {
      // Une main vient de lâcher : on fige, ou on annule si le cadre est trop petit
      const [x0, y0, x1, y1] = this.rect;
      if (x1 - x0 < MIN_SIZE || y1 - y0 < MIN_SIZE) {
        this.rect = null;
        this.state = "idle";
      } else {
        this.state = "frozen";
      }
      for (const p of pinches) this.stale.add(p.key);
      return;
    }
    const fresh = pinches.filter((p) => !this.stale.has(p.key));
    if (this.rect && fresh.length === 1) {
      const p = fresh[0].p;
      if (this.state === "frozen" && this._inside(p)) {
        this.state = "moving";
        this.grab = p;
      }
      if (this.state === "moving" && this.grab) {
        const dx = p[0] - this.grab[0];
        const dy = p[1] - this.grab[1];
        const [x0, y0, x1, y1] = this.rect;
        const w = x1 - x0, h = y1 - y0;
        const nx = Math.min(Math.max(x0 + dx, 0), this.w - w);
        const ny = Math.min(Math.max(y0 + dy, 0), this.h - h);
        this.rect = [nx, ny, nx + w, ny + h];
        this.grab = p;
      }
      return;
    }
    if (this.state === "moving") {
      this.state = "frozen";
      this.grab = null;
    }
  }

  clear() {
    this.rect = null;
    this.state = "idle";
  }

  get busy() {
    return this.pinches.length > 0;
  }

  _inside(p) {
    const [x0, y0, x1, y1] = this.rect;
    return p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1;
  }

  _clamp([x0, y0, x1, y1]) {
    const c = (v, m) => Math.min(Math.max(v, 0), m);
    return [c(x0, this.w), c(y0, this.h), c(x1, this.w), c(y1, this.h)];
  }
}
