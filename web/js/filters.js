// Filtre « One Euro » (Casiez et al., 2012) : lisse les points qui tremblent sans
// ajouter de retard quand ils bougent vite.
//
// Idée : un filtre passe-bas dont la fréquence de coupure monte avec la vitesse.
//   - main presque immobile → coupure basse → on gomme le tremblement ;
//   - main rapide          → coupure haute → le filtre suit sans traîner.
//   fc = minCutoff + beta · |vitesse|

const alphaFor = (cutoff, dt) => {
  const tau = 1 / (2 * Math.PI * cutoff);
  return 1 / (1 + tau / dt);
};

export class OneEuro {
  constructor({ minCutoff = 1.0, beta = 0.02, dCutoff = 1.0 } = {}) {
    Object.assign(this, { minCutoff, beta, dCutoff });
    this.x = null;
    this.dx = null;
    this.t = null;
  }

  /** v : nombre ou tableau de nombres ; t : secondes. */
  filter(v, t) {
    const arr = Array.isArray(v) ? v : [v];
    if (this.x === null || t <= this.t) {
      this.x = arr.slice();
      this.dx = arr.map(() => 0);
      this.t = t;
      return v;
    }
    const dt = Math.min(t - this.t, 0.25);
    this.t = t;
    const ad = alphaFor(this.dCutoff, dt);
    const speed = [];
    for (let i = 0; i < arr.length; i++) {
      const d = (arr[i] - this.x[i]) / dt;
      this.dx[i] += ad * (d - this.dx[i]);
      speed.push(this.dx[i] * this.dx[i]);
    }
    const a = alphaFor(this.minCutoff + this.beta * Math.sqrt(speed.reduce((s, x) => s + x, 0)), dt);
    for (let i = 0; i < arr.length; i++) this.x[i] += a * (arr[i] - this.x[i]);
    return Array.isArray(v) ? this.x.slice() : this.x[0];
  }

  reset() {
    this.x = null;
  }
}
