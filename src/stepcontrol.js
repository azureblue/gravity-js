import { loadWGSL, withConsts } from './wgsl.js';
import { Settings } from './settings.js';
import { formatDuration } from './units.js';
import { radiusOf } from './bodysoftening.js';

// The adaptive global time step: every body takes the same step, set each step
// from the pairs that matter (see shaders/step_control.wgsl for the scheme). The
// GPU version keeps dt and the sim time on the GPU (no read-back in the loop);
// CpuStepControl does the same on the CPU pages.

const WG = 256;
const HMAX = 8192;
const REAL = 2; // vel.w (type) of planets, stars and black holes // heavy-list capacity (beyond: those bodies' pairs are not checked)
const CLOCK_SIZE = 112;
const CONTROL_OFFSET = 48; // the page-written part of the clock (dtMax ...)

// Mass moments of the bodies: the energy budget's scale M² / R (R: rms radius about
// the center of mass), kept up to date as bodies are added. Also the heaviest mass.
class Moments {
  constructor() { this.clear(); }
  clear() {
    this.m = this.mx = this.my = this.mz = this.mr2 = 0;
    this.maxMass = 0;
  }
  add(pos) {
    for (let i = 0; i < pos.length; i += 4) {
      const x = pos[i], y = pos[i + 1], z = pos[i + 2], m = pos[i + 3];
      if (!(m > 0)) continue;
      this.m += m;
      this.mx += m * x;
      this.my += m * y;
      this.mz += m * z;
      this.mr2 += m * (x * x + y * y + z * z);
      if (m > this.maxMass) this.maxMass = m;
    }
  }
  // M² / R, R at least `minR`
  energyScale(minR) {
    const M = this.m;
    if (!(M > 0)) return 0;
    const cx = this.mx / M, cy = this.my / M, cz = this.mz / M;
    const R = Math.sqrt(Math.max(this.mr2 / M - (cx * cx + cy * cy + cz * cz), 0));
    return (M * M) / Math.max(R, minR);
  }
}

// The scheme's numbers from the page's settings.
// ui: dt (the largest step), softening, G; adaptive (boolean); bodySoftening (k) and units
// (pairs of real bodies are softened by their radii, bodysoftening.js).
function controlValues(ui, moments) {
  const s = Settings.timeStep;
  const eps = Math.max(ui.softening, 1e-6);
  const budget = s.energyAcc * moments.energyScale(eps);
  const eta = Math.max(s.eta, 1e-4);
  // the heavy list's threshold (step_control.wgsl); no budget: every body
  const heavyMass = budget > 0 ? Math.sqrt((budget ** 0.75 * eps ** 2.25) / (Math.sqrt(2 * Math.max(ui.G, 1e-9)) * ui.dt)) / 2 : 0;
  return {
    dtMax: ui.dt,
    dtMin: ui.dt * s.minStep,
    eta,
    budget,
    heavyMass,
    G: ui.G,
    eps2: eps * eps,
    adaptive: !!ui.adaptive,
    growth: s.growth,
    bodySoft: ui.bodySoftening ?? 0,
    units: ui.units,
  };
}

export class StepControl {
  static async create(device) {
    return new StepControl(device, await loadWGSL(new URL('./shaders/step_control.wgsl', import.meta.url)));
  }

  constructor(device, source) {
    this.device = device;
    const layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.layout = layout;
    const module = device.createShaderModule({ label: 'step control', code: withConsts(source, { WG, HMAX }) });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    this.p = {};
    for (const entryPoint of ['collect', 'pairs', 'plan', 'finish'])
      this.p[entryPoint] = device.createComputePipeline({ label: `step ${entryPoint}`, layout: pipelineLayout, compute: { module, entryPoint } });

    const S = GPUBufferUsage.STORAGE, DST = GPUBufferUsage.COPY_DST, SRC = GPUBufferUsage.COPY_SRC;
    this.buffer = device.createBuffer({ label: 'clock', size: CLOCK_SIZE, usage: S | DST | SRC });
    this.heavy = device.createBuffer({ label: 'heavy list', size: 32 * HMAX, usage: S });
    this.readback = device.createBuffer({ size: CLOCK_SIZE, usage: GPUBufferUsage.MAP_READ | DST });
    this.readBusy = false;
    this.bindGroups = new Map();
    this.moments = new Moments();
    this.count = 0;
    this.adaptive = false;
    // read back (stats): sim time, current step, the last step's shortest pair step, heavy list length
    this.time = 0;
    this.dt = 0;
    this.lastMin = Infinity;
    this.lastHeavy = 0;
    this.epoch = 0; // bumps on reset: read-backs from before are dropped
  }

  // A new state (count bodies, positions `pos`). The step starts at dt / 1024 and grows.
  reset(pos, dt) {
    this.moments.clear();
    this.moments.add(pos);
    this.count = pos.length / 4;
    const data = new ArrayBuffer(CONTROL_OFFSET);
    const f = new Float32Array(data), u = new Uint32Array(data);
    f[0] = f[1] = dt / 1024;
    f[4] = dt / 1024; // dtPrev
    u[6] = 0x7f7fffff; // minStep: none (the largest f32)
    u[8] = 0x7f7fffff;
    this.device.queue.writeBuffer(this.buffer, 0, data);
    this.time = 0;
    this.dt = dt / 1024;
    this.lastMin = Infinity;
    this.epoch++;
  }

  // The clock state (sim time, step) from a read-back copy of the buffer (compact.js): the
  // bodies were reloaded, the time goes on.
  restore(bytes) {
    this.device.queue.writeBuffer(this.buffer, 0, bytes, 0, CONTROL_OFFSET);
    const f = new Float32Array(bytes);
    this.time = f[2] + f[3];
    this.dt = f[0];
    this.epoch++;
  }

  // Bodies were added (count afterwards: n).
  add(pos, n) {
    this.moments.add(pos);
    this.count = n;
  }

  // Bind group for the state in (pos, vel); cached per buffer pair.
  bindGroup(pos, vel) {
    let byVel = this.bindGroups.get(pos);
    if (!byVel) this.bindGroups.set(pos, (byVel = new Map()));
    let bg = byVel.get(vel);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.layout,
        entries: [this.buffer, pos, vel, this.heavy].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      byVel.set(vel, bg);
    }
    return bg;
  }

  // Drop cached bind groups (the simulation reallocated its buffers).
  forget() {
    this.bindGroups.clear();
  }

  // The page's settings for the coming steps. ui: dt, softening, G, adaptive.
  configure(ui) {
    const c = controlValues(ui, this.moments);
    this.values = c;
    this.adaptive = c.adaptive;
    const data = new ArrayBuffer(CLOCK_SIZE - CONTROL_OFFSET);
    const f = new Float32Array(data), u = new Uint32Array(data);
    f[0] = c.dtMax;
    f[1] = c.dtMin;
    f[2] = c.eta;
    f[3] = c.budget;
    f[4] = c.bodySoft;
    f[5] = c.heavyMass;
    f[6] = c.G;
    f[7] = c.eps2;
    u[8] = this.count;
    u[9] = c.adaptive ? 1 : 0;
    f[10] = c.growth;
    f[12] = c.units?.mass ?? 1;
    f[13] = c.units?.lengthAU ?? 1;
    this.device.queue.writeBuffer(this.buffer, CONTROL_OFFSET, data);
  }

  // Start of a step (state in pos/vel): choose its dt.
  begin(pass, pos, vel) {
    const bg = (this.current = this.bindGroup(pos, vel));
    pass.setBindGroup(0, bg);
    if (this.adaptive && this.count > 0) {
      const groups = Math.ceil(this.count / WG);
      pass.setPipeline(this.p.collect);
      pass.dispatchWorkgroups(groups);
      pass.setPipeline(this.p.pairs);
      pass.dispatchWorkgroups(groups);
    }
    pass.setPipeline(this.p.plan);
    pass.dispatchWorkgroups(1);
  }

  // End of a step: the sim time advances.
  finish(pass) {
    pass.setBindGroup(0, this.current);
    pass.setPipeline(this.p.finish);
    pass.dispatchWorkgroups(1);
  }

  // Read the clock back (stats): call after the frame's steps, then collect() after submit.
  request(encoder) {
    if (this.readBusy) return false;
    encoder.copyBufferToBuffer(this.buffer, 0, this.readback, 0, CLOCK_SIZE);
    this.readPending = true;
    return true;
  }

  collect() {
    if (!this.readPending) return;
    this.readPending = false;
    this.readBusy = true;
    const epoch = this.epoch;
    this.readback.mapAsync(GPUMapMode.READ).then(() => {
      const data = this.readback.getMappedRange().slice(0);
      this.readback.unmap();
      this.readBusy = false;
      if (epoch !== this.epoch) return;
      const f = new Float32Array(data), u = new Uint32Array(data);
      this.time = f[2] + f[3];
      this.dt = f[0];
      this.lastMin = f[8] > 1e38 ? Infinity : f[8];
      this.lastHeavy = u[9];
      this.steps = u[5];
    });
  }
}

// The same scheme on the CPU (cpu.html, cpu-bh.html): the pages hold the state in
// typed arrays between steps. dt and kick for each step come from next().
export class CpuStepControl {
  constructor() {
    this.moments = new Moments();
    this.time = 0;
    this.dt = 0;
    this.dtPrev = 0;
    this.lastMin = Infinity;
    this.lastHeavy = 0;
    this.values = null;
  }

  reset(pos, dt) {
    this.moments.clear();
    this.moments.add(pos);
    this.time = 0;
    this.dtPrev = this.dt = dt / 1024;
    this.lastMin = Infinity;
  }

  add(pos) {
    this.moments.add(pos);
  }

  // The bodies were replaced by these (merged-away ones removed, compact.js); the time goes on.
  rebase(pos) {
    this.moments.clear();
    this.moments.add(pos);
  }

  configure(ui) {
    this.values = controlValues(ui, this.moments);
  }

  // The coming step for the state pos/vel (4 floats per body, n bodies): { dt, kick }.
  next(pos, vel, n) {
    const c = this.values;
    let dt = c.dtMax;
    if (c.adaptive) {
      const found = shortestPairStep(pos, vel, n, c);
      this.lastMin = found;
      dt = Math.min(Math.max(Math.min(found, c.growth * this.dtPrev), c.dtMin), c.dtMax);
    } else {
      this.lastMin = Infinity;
    }
    const kick = 0.5 * (this.dtPrev + dt);
    this.dt = dt;
    return { dt, kick };
  }

  // The step was taken.
  done() {
    this.time += this.dt;
    this.dtPrev = this.dt;
  }
}

// step_control.wgsl's collect + pairs, in JavaScript (the pair step inlined: this runs
// on the page's main thread every step, bodies × heavy list).
function shortestPairStep(pos, vel, n, c) {
  const k = c.bodySoft > 0 ? c.bodySoft : 0;
  // the heavy list: real bodies (planets, stars, black holes) and heavy ones
  const idx = [];
  let dustMax = 0; // the heaviest body that isn't real
  for (let i = 0; i < n; i++) {
    const m = pos[4 * i + 3];
    const real = vel[4 * i + 3] >= REAL;
    if (!real && m > dustMax) dustMax = m;
    if (m > 0 && (m >= c.heavyMass || real)) idx.push(i);
  }
  const H = idx.length;
  if (H === 0) return Infinity;
  const hx = new Float64Array(H), hy = new Float64Array(H), hz = new Float64Array(H), hm = new Float64Array(H);
  const hvx = new Float64Array(H), hvy = new Float64Array(H), hvz = new Float64Array(H), hr = new Float64Array(H);
  const hreal = new Uint8Array(H);
  idx.forEach((j, h) => {
    hx[h] = pos[4 * j]; hy[h] = pos[4 * j + 1]; hz[h] = pos[4 * j + 2]; hm[h] = pos[4 * j + 3];
    hvx[h] = vel[4 * j]; hvy[h] = vel[4 * j + 1]; hvz[h] = vel[4 * j + 2];
    hreal[h] = vel[4 * j + 3] >= REAL ? 1 : 0;
    hr[h] = hreal[h] && k ? k * radiusOf(pos, vel, j, c.units) : 0; // radius for the pair softening
  });
  const { eta, budget, G, eps2 } = c;
  const etaMin = Math.min(0.5, eta);
  // Per heavy body, the distance beyond which no pair with a body that isn't real (mass <= dustMax)
  // can need a step below dtMax (the test below, solved for r): those pairs are skipped by distance.
  const reach2 = new Float64Array(H);
  const lim2 = c.dtMax * c.dtMax;
  for (let h = 0; h < H; h++) {
    const mu = G * (dustMax + hm[h]);
    const bound2 = (r) => Math.max(eta * eta, budget > 0 ? (budget * r) / (dustMax * hm[h]) : 0) * ((r * r * r) / mu) * etaMin;
    if (!(mu > 0) || !(dustMax > 0)) { reach2[h] = 0; continue; }
    let lo = 1e-30, hi = 1e30; // bisection in log r
    for (let it = 0; it < 80; it++) {
      const mid = Math.sqrt(lo * hi);
      if (bound2(mid) < lim2) lo = mid;
      else hi = mid;
    }
    reach2[h] = hi * hi * 1.0001;
  }
  // only steps below the largest matter
  let best = c.dtMax, best2 = best * best;
  for (let i = 0; i < n; i++) {
    const mi = pos[4 * i + 3];
    if (!(mi > 0)) continue;
    const x = pos[4 * i], y = pos[4 * i + 1], z = pos[4 * i + 2];
    const vx = vel[4 * i], vy = vel[4 * i + 1], vz = vel[4 * i + 2];
    const realI = vel[4 * i + 3] >= REAL;
    const ri = realI && k ? k * radiusOf(pos, vel, i, c.units) : 0;
    for (let h = 0; h < H; h++) {
      const dx = hx[h] - x, dy = hy[h] - y, dz = hz[h] - z;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 === 0) continue; // itself
      const real = realI && hreal[h] === 1;
      if (!realI && d2 >= reach2[h]) continue; // too far to matter (see reach2)
      let r2 = d2 + eps2;
      if (real && k) {
        const e = ri > hr[h] ? ri : hr[h];
        if (e * e > eps2) r2 = d2 + e * e; // a pair of real bodies: softened by the larger radius
      }
      // pairStep (step_control.wgsl), after a cheap test: the step is at least
      // η_p sqrt(r³ / G msum) min(1/√2, sqrt(η)) (both times; see the WGSL), so most dust pairs stop here
      const r = Math.sqrt(r2);
      const mj = hm[h];
      const mu = G * (mi + mj);
      if (!(mu > 0)) continue;
      const pe2 = real || !(budget > 0) ? eta * eta : Math.max(eta * eta, (budget * r) / (mi * mj));
      if (pe2 * ((r2 * r) / mu) * etaMin >= best2) continue;
      const pe = Math.sqrt(pe2);
      let tau = Math.sqrt((r2 * r) / mu) * Math.SQRT1_2;
      const wx = hvx[h] - vx, wy = hvy[h] - vy, wz = hvz[h] - vz;
      const dv2 = wx * wx + wy * wy + wz * wz;
      if (dv2 > 0) {
        let fb = r / Math.sqrt(dv2);
        const xe = ((r * dv2) / mu) * pe;
        if (xe > 1) fb *= Math.sqrt(xe);
        if (fb < tau) tau = fb;
      }
      const st = pe * tau;
      if (st < best) {
        best = st;
        best2 = st * st;
      }
    }
  }
  return best;
}

// The stats line: the current step, and its share of the largest when shorter.
export function formatStep(dt, dtMax, units, adaptive) {
  const text = formatDuration(dt, units);
  if (!adaptive) return `${text} (fixed)`;
  const share = dt / dtMax;
  return share >= 0.999 ? `${text} (max)` : `${text} (${share >= 0.01 ? (100 * share).toFixed(0) : (100 * share).toPrecision(1)}% of max)`;
}

// A panel checkbox bound to ui[key].
export function bindCheckbox(ui, key, input) {
  input.checked = !!ui[key];
  input.addEventListener('change', () => (ui[key] = input.checked));
}

// The panel's "Adaptive step" checkbox (id adaptive) bound to ui.adaptive.
export function bindAdaptive(ui, input) {
  input.checked = ui.adaptive;
  input.addEventListener('change', () => (ui.adaptive = input.checked));
}
