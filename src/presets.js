// Initial conditions. Units: G = 1. Heavy bodies (cores, stars, planets) are
// stored first and their number returned as `heavy`. All presets write z = 0 (2D);
// the buffers are already vec4 so 3D presets only need to fill z / vz.

function mulberry32(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeGauss(rand) {
  return () => {
    const u = Math.max(rand(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
  };
}

class Bodies {
  constructor(n) {
    this.n = n;
    this.pos = new Float32Array(4 * n);
    this.vel = new Float32Array(4 * n);
    this.i = 0;
  }

  add(x, y, z, m, vx, vy, vz) {
    const k = 4 * this.i++;
    this.pos[k] = x;
    this.pos[k + 1] = y;
    this.pos[k + 2] = z;
    this.pos[k + 3] = m;
    this.vel[k] = vx;
    this.vel[k + 1] = vy;
    this.vel[k + 2] = vz;
  }

  swapBodies(a, c) {
    for (const arr of [this.pos, this.vel]) {
      for (let k = 0; k < 4; k++) {
        const t = arr[4 * a + k];
        arr[4 * a + k] = arr[4 * c + k];
        arr[4 * c + k] = t;
      }
    }
  }

  // Remove net momentum so the system doesn't drift off screen.
  zeroMomentum() {
    let px = 0, py = 0, pz = 0, mt = 0;
    for (let k = 0; k < 4 * this.n; k += 4) {
      const m = this.pos[k + 3];
      px += m * this.vel[k];
      py += m * this.vel[k + 1];
      pz += m * this.vel[k + 2];
      mt += m;
    }
    for (let k = 0; k < 4 * this.n; k += 4) {
      this.vel[k] -= px / mt;
      this.vel[k + 1] -= py / mt;
      this.vel[k + 2] -= pz / mt;
    }
    return this;
  }
}

// Softened circular speed: a = G M r / (r^2 + eps^2)^1.5, v = sqrt(a r).
function circularSpeed(G, M, r, eps) {
  return Math.sqrt((G * M * r * r) / Math.pow(r * r + eps * eps, 1.5));
}

// Central heavy body + exponential disk on (approximately) circular orbits.
function addGalaxy(b, count, rand, gauss, o) {
  const { x = 0, y = 0, vx = 0, vy = 0, R = 1, Mdisk = 1, spin = 1, eps, dispersion = 0.06, heavyOnly = false } = o;
  // In "heavy only" mode the disk doesn't attract, so its mass goes into the core
  // (keeps the same total mass / orbital speeds at the edge).
  const Mcore = heavyOnly ? o.Mcore + Mdisk : o.Mcore;
  const diskPull = heavyOnly ? 0 : Mdisk;
  b.add(x, y, 0, Mcore, vx, vy, 0);

  const h = R / 3;
  const norm = 1 - (1 + R / h) * Math.exp(-R / h);
  const mp = Mdisk / (count - 1);
  for (let k = 0; k < count - 1; k++) {
    let r;
    do {
      r = -h * Math.log(Math.max(rand() * rand(), 1e-12)); // Gamma(2, h)
    } while (r > R || r < 0.04 * R);
    const th = rand() * 2 * Math.PI;
    const xr = r / h;
    const Menc = Mcore + (diskPull * (1 - (1 + xr) * Math.exp(-xr))) / norm;
    const v = circularSpeed(1, Menc, r, eps);
    const c = Math.cos(th), s = Math.sin(th);
    b.add(
      x + c * r,
      y + s * r,
      0,
      mp,
      vx - s * v * spin + gauss() * dispersion * v,
      vy + c * v * spin + gauss() * dispersion * v,
      0,
    );
  }
}

export const PRESETS = {
  galaxy: {
    name: 'Spiral galaxy',
    view: { cx: 0, cy: 0, halfHeight: 1.3 },
    dt: 0.001,
    softening: 0.02,
    speedScale: 3.0,
    generate(n, rand, gauss, { heavyOnly }) {
      const b = new Bodies(n);
      addGalaxy(b, n, rand, gauss, { Mcore: 1, Mdisk: 1, eps: this.softening, heavyOnly });
      return { pos: b.zeroMomentum().pos, vel: b.vel, massRef: 1 / n, heavy: 1 };
    },
  },

  collision: {
    name: 'Galaxy collision',
    view: { cx: 0, cy: 0, halfHeight: 3.2 },
    dt: 0.002,
    softening: 0.02,
    speedScale: 1.6,
    generate(n, rand, gauss, { heavyOnly }) {
      const b = new Bodies(n);
      const half = n >> 1;
      const common = { R: 1, Mcore: 0.5, Mdisk: 0.5, eps: this.softening, heavyOnly };
      // Both cores first, so "heavy only" mode can use them as the only sources.
      addGalaxy(b, half, rand, gauss, { ...common, x: -2.2, y: -0.7, vx: 0.3, spin: 1 });
      addGalaxy(b, n - half, rand, gauss, { ...common, x: 2.2, y: 0.7, vx: -0.3, spin: 1 });
      b.swapBodies(1, half);
      return { pos: b.zeroMomentum().pos, vel: b.vel, massRef: 0.5 / half, heavy: 2 };
    },
  },

  protoplanetary: {
    name: 'Star + planets + dust',
    view: { cx: 0, cy: 0, halfHeight: 2.4 },
    dt: 0.001,
    softening: 0.005,
    speedScale: 1.7,
    generate(n, rand, gauss) {
      const b = new Bodies(n);
      const eps = this.softening;
      b.add(0, 0, 0, 1, 0, 0, 0);
      const planets = [
        [0.7, 0.003],
        [1.15, 0.001],
        [1.75, 0.002],
      ];
      for (const [r, m] of planets) {
        const th = rand() * 2 * Math.PI;
        const v = circularSpeed(1, 1, r, eps);
        b.add(r * Math.cos(th), r * Math.sin(th), 0, m, -Math.sin(th) * v, Math.cos(th) * v, 0);
      }
      const dust = n - 1 - planets.length;
      const mp = 1e-3 / dust;
      const r0 = 0.35, r1 = 2.2;
      for (let k = 0; k < dust; k++) {
        const r = Math.sqrt(r0 * r0 + (r1 * r1 - r0 * r0) * rand());
        const th = rand() * 2 * Math.PI;
        const v = circularSpeed(1, 1, r, eps) * (1 + 0.004 * gauss());
        const vr = 0.004 * v * gauss();
        const c = Math.cos(th), s = Math.sin(th);
        b.add(c * r, s * r, 0, mp, -s * v + c * vr, c * v + s * vr, 0);
      }
      return { pos: b.zeroMomentum().pos, vel: b.vel, massRef: mp, heavy: 1 + planets.length };
    },
  },

  collapse: {
    name: 'Cold collapse (rotating disk)',
    view: { cx: 0, cy: 0, halfHeight: 1.3 },
    dt: 0.001,
    softening: 0.02,
    speedScale: 2.0,
    // No heavy bodies: "heavy only" mode falls back to all pairs.
    generate(n, rand) {
      const b = new Bodies(n);
      const m = 1 / n;
      const omega = 0.35;
      for (let k = 0; k < n; k++) {
        const r = Math.sqrt(rand());
        const th = rand() * 2 * Math.PI;
        const c = Math.cos(th), s = Math.sin(th);
        b.add(c * r, s * r, 0, m, -s * r * omega, c * r * omega, 0);
      }
      return { pos: b.zeroMomentum().pos, vel: b.vel, massRef: m, heavy: 0 };
    },
  },
};

export function generatePreset(key, n, seed = 1, opts = { heavyOnly: false }) {
  const rand = mulberry32(seed);
  const gauss = makeGauss(rand);
  return PRESETS[key].generate(n, rand, gauss, opts);
}

// A single galaxy as new bodies (for the galaxy tool): core first, then the disk.
export function makeGalaxy({ count, x, y, vx = 0, vy = 0, R = 0.5, Mcore = 0.5, Mdisk = 0.1, spin = 1, eps = 0.02, seed = (Math.random() * 2 ** 31) | 0 }) {
  const rand = mulberry32(seed);
  const gauss = makeGauss(rand);
  const b = new Bodies(count);
  addGalaxy(b, count, rand, gauss, { x, y, vx, vy, R, Mcore, Mdisk, spin, eps });
  return { pos: b.pos, vel: b.vel };
}
