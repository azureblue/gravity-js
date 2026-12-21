import { Settings } from './settings.js';

// Body types (stored in vel.w; every solver carries it along untouched). They
// only change how a body is drawn (see src/shaders/particles.wgsl).
export const TYPE = { particle: 0, debris: 1, planet: 2, star: 3, hole: 4 };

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

  add(x, y, z, m, vx, vy, vz, type = TYPE.particle) {
    const k = 4 * this.i++;
    this.pos[k] = x;
    this.pos[k + 1] = y;
    this.pos[k + 2] = z;
    this.pos[k + 3] = m;
    this.vel[k] = vx;
    this.vel[k + 1] = vy;
    this.vel[k + 2] = vz;
    this.vel[k + 3] = type;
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
  const { x = 0, y = 0, vx = 0, vy = 0, R = 1, Mdisk = 1, spin = 1, eps, dispersion = 0.06, heavyOnly = false,
    coreType = TYPE.hole, diskType = TYPE.particle } = o;
  // In "heavy only" mode the disk doesn't attract, so its mass goes into the core
  // (keeps the same total mass / orbital speeds at the edge).
  const Mcore = heavyOnly ? o.Mcore + Mdisk : o.Mcore;
  const diskPull = heavyOnly ? 0 : Mdisk;
  b.add(x, y, 0, Mcore, vx, vy, 0, coreType);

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
      diskType,
    );
  }
}

// J2000 mean orbital elements (a: AU, e, L: mean longitude, peri: longitude of
// perihelion, in degrees) and masses (solar masses), flattened to the ecliptic.
const PLANETS = [
  { name: 'Mercury', a: 0.38710, e: 0.20563, L: 252.25, peri: 77.46, m: 1.6601e-7 },
  { name: 'Venus', a: 0.72333, e: 0.00677, L: 181.98, peri: 131.60, m: 2.4478e-6 },
  { name: 'Earth', a: 1.00000, e: 0.01671, L: 100.46, peri: 102.94, m: 3.0035e-6 },
  { name: 'Mars', a: 1.52368, e: 0.09340, L: 355.45, peri: 336.04, m: 3.2272e-7 },
  { name: 'Jupiter', a: 5.20260, e: 0.04849, L: 34.40, peri: 14.33, m: 9.5479e-4 },
  { name: 'Saturn', a: 9.55491, e: 0.05551, L: 49.94, peri: 93.06, m: 2.8589e-4 },
  { name: 'Uranus', a: 19.2184, e: 0.04630, L: 313.23, peri: 173.01, m: 4.3662e-5 },
  { name: 'Neptune', a: 30.1104, e: 0.00899, L: 304.88, peri: 48.12, m: 5.1514e-5 },
  { name: 'Pluto', a: 39.482, e: 0.2488, L: 238.93, peri: 224.07, m: 6.58e-9 },
];
const EARTH_MASS = 3.0035e-6;
// The Moon's orbit around Earth (mean elements; its node and perigee precess, so the angles are nominal).
const MOON = { name: 'Moon', a: 0.0025696, e: 0.0549, L: 218.32, peri: 83.35, m: 3.6943e-8 };

// Position and velocity (x, y, vx, vy) on a Kepler orbit around a mass mu (G = 1).
function keplerToState({ a, e, L, peri }, mu) {
  const rad = Math.PI / 180;
  const M = (L - peri) * rad; // mean anomaly
  let E = M;
  for (let i = 0; i < 30; i++) E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E)); // Newton on Kepler's equation
  const nu = 2 * Math.atan2(Math.sqrt(1 + e) * Math.sin(E / 2), Math.sqrt(1 - e) * Math.cos(E / 2));
  const r = a * (1 - e * Math.cos(E));
  const p = a * (1 - e * e);
  const w = peri * rad;
  const vr = Math.sqrt(mu / p) * e * Math.sin(nu); // radial and transverse speed
  const vt = Math.sqrt(mu / p) * (1 + e * Math.cos(nu));
  const th = nu + w;
  const c = Math.cos(th), s = Math.sin(th);
  return [r * c, r * s, vr * c - vt * s, vr * s + vt * c];
}

// Positions × s, velocities / sqrt(s): the same system, s times larger (G = 1, same masses).
const DEBRIS_SCALE = 10;
function scaled(b, s) {
  const pos = b.pos, vel = b.vel, k = 1 / Math.sqrt(s);
  for (let i = 0; i < pos.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      pos[i + c] *= s;
      vel[i + c] *= k;
    }
  }
  return { pos, vel };
}

// Each scenario's dt, softening, view, colors and η are in settings.js (Settings.scenarios).
export const PRESETS = {
  galaxy: {
    name: 'Spiral galaxy',
    generate(n, rand, gauss, { heavyOnly }) {
      const b = new Bodies(n);
      addGalaxy(b, n, rand, gauss, { Mcore: 1, Mdisk: 1, eps: this.softening, heavyOnly });
      return { pos: b.zeroMomentum().pos, vel: b.vel, massRef: 1 / n, heavy: 1 };
    },
  },

  collision: {
    name: 'Galaxy collision',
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
    generate(n, rand, gauss) {
      const b = new Bodies(n);
      const eps = this.softening;
      b.add(0, 0, 0, 1, 0, 0, 0, TYPE.star);
      const planets = [
        [0.7, 0.003],
        [1.15, 0.001],
        [1.75, 0.002],
      ];
      for (const [r, m] of planets) {
        const th = rand() * 2 * Math.PI;
        const v = circularSpeed(1, 1, r, eps);
        b.add(r * Math.cos(th), r * Math.sin(th), 0, m, -Math.sin(th) * v, Math.cos(th) * v, 0, TYPE.planet);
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
        b.add(c * r, s * r, 0, mp, -s * v + c * vr, c * v + s * vr, 0, TYPE.debris);
      }
      return { pos: b.zeroMomentum().pos, vel: b.vel, massRef: mp, heavy: 1 + planets.length };
    },
  },

  solar: {
    name: 'Solar system',
    // Units: AU, solar masses, G = 1, so one time unit is 1/(2π) year (~58 days).
    generate(n, rand, gauss) {
      const b = new Bodies(n);
      b.add(0, 0, 0, 1, 0, 0, 0, TYPE.star);
      let earth = null;
      for (const pl of PLANETS) {
        const [x, y, vx, vy] = keplerToState(pl, 1 + pl.m);
        b.add(x, y, 0, pl.m, vx, vy, 0, TYPE.planet);
        if (pl.name === 'Earth') earth = [x, y, vx, vy];
      }
      // The Moon, relative to Earth.
      const [mx, my, mvx, mvy] = keplerToState(MOON, EARTH_MASS + MOON.m);
      b.add(earth[0] + mx, earth[1] + my, 0, MOON.m, earth[2] + mvx, earth[3] + mvy, 0, TYPE.planet);

      // The rest: asteroid belt (80%) and Kuiper belt, as massless-ish debris.
      const rest = n - b.i;
      const mDebris = 1e-13;
      for (let k = 0; k < rest; k++) {
        const kuiper = k >= Math.floor(rest * 0.8);
        const a = kuiper ? 39 + 9 * rand() : 2.1 + 1.2 * rand();
        const e = (kuiper ? 0.1 : 0.15) * rand();
        const el = { a, e, L: 360 * rand(), peri: 360 * rand() };
        const [x, y, vx, vy] = keplerToState(el, 1);
        b.add(x, y, 0, mDebris, vx, vy, 0, TYPE.debris);
      }
      return { pos: b.zeroMomentum().pos, vel: b.vel, massRef: mDebris, heavy: 1 + PLANETS.length + 1 };
    },
  },

  collapse: {
    name: 'Cold collapse (rotating disk)',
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

  // The galaxy and the cold collapse as debris (which merges on contact, see bodysoftening.js), in
  // AU and solar masses, 10 times larger (velocities / sqrt(10): the same dynamics): at unit size
  // the debris (1/n solar masses each) would overlap from the start.
  debrisDisk: {
    name: 'Debris disk (star + debris)',
    generate(n, rand, gauss, { heavyOnly }) {
      const b = new Bodies(n);
      addGalaxy(b, n, rand, gauss, { Mcore: 1, Mdisk: 1, eps: this.softening / DEBRIS_SCALE, heavyOnly, coreType: TYPE.star, diskType: TYPE.debris });
      return { ...scaled(b.zeroMomentum(), DEBRIS_SCALE), massRef: 1 / n, heavy: 1 };
    },
  },

  debrisCollapse: {
    name: 'Cold collapse of debris',
    generate(n, rand) {
      const b = new Bodies(n);
      const m = 1 / n;
      const omega = 0.35;
      for (let k = 0; k < n; k++) {
        const r = Math.sqrt(rand());
        const th = rand() * 2 * Math.PI;
        const c = Math.cos(th), s = Math.sin(th);
        b.add(c * r, s * r, 0, m, -s * r * omega, c * r * omega, 0, TYPE.debris);
      }
      return { ...scaled(b.zeroMomentum(), DEBRIS_SCALE), massRef: m, heavy: 0 };
    },
  },

  empty: {
    name: 'Empty (add bodies with the tools)',
    // No bodies whatever the count; colors are scaled for the brush's bodies.
    generate() {
      return { pos: new Float32Array(0), vel: new Float32Array(0), massRef: Settings.tools.brush.mass, heavy: 0 };
    },
  },
};

for (const [key, preset] of Object.entries(PRESETS)) {
  const s = Settings.scenarios[key];
  Object.assign(preset, s, { heavyOnly: !!s.heavyOnly, view: { cx: 0, cy: 0, halfHeight: s.halfHeight } });
}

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
