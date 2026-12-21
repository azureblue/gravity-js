import { loadWGSL, withConsts } from './wgsl.js';
import { Settings } from './settings.js';
import { formatDuration } from './units.js';

// The adaptive global time step: every body takes the same step, set each step
// from the pairs that matter (see shaders/step_control.wgsl for the scheme). The
// GPU version keeps dt and the sim time on the GPU (no read-back in the loop);
// CpuStepControl does the same on the CPU pages.

const WG = 256;
const HMAX = 8192;
const REAL = 2; // vel.w (type) of planets, stars and black holes // heavy-list capacity (beyond: those bodies' pairs are not checked)
const CLOCK_SIZE = 96;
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
// ui: dt (the largest step), softening, G; adaptive (boolean).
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
    f[5] = c.heavyMass;
    f[6] = c.G;
    f[7] = c.eps2;
    u[8] = this.count;
    u[9] = c.adaptive ? 1 : 0;
    f[10] = c.growth;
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

// step_control.wgsl's collect + pairs, in JavaScript.
function shortestPairStep(pos, vel, n, c) {
  const heavy = [];
  for (let i = 0; i < n; i++) {
    const m = pos[4 * i + 3];
    if (m > 0 && (m >= c.heavyMass || vel[4 * i + 3] >= REAL)) heavy.push(i);
  }
  let best = Infinity;
  if (heavy.length === 0) return best;
  for (let i = 0; i < n; i++) {
    const mi = pos[4 * i + 3];
    if (!(mi > 0)) continue;
    const x = pos[4 * i], y = pos[4 * i + 1], z = pos[4 * i + 2];
    for (const j of heavy) {
      const mj = pos[4 * j + 3];
      const dx = pos[4 * j] - x, dy = pos[4 * j + 1] - y, dz = pos[4 * j + 2] - z;
      const d2 = dx * dx + dy * dy + dz * dz;
      const r2 = d2 + c.eps2;
      if (d2 === 0) continue;
      const s = pairStep(
        r2,
        vel[4 * j] - vel[4 * i], vel[4 * j + 1] - vel[4 * i + 1], vel[4 * j + 2] - vel[4 * i + 2],
        mi * mj, mi + mj, vel[4 * i + 3] >= REAL && vel[4 * j + 3] >= REAL, c,
      );
      if (s < best) best = s;
    }
  }
  return best;
}

function pairStep(r2, dvx, dvy, dvz, mprod, msum, real, c) {
  const r = Math.sqrt(r2);
  let eta = c.eta;
  if (!real && c.budget > 0) eta = Math.max(eta, Math.sqrt((c.budget * r) / mprod));
  const mu = c.G * msum;
  let tau = Infinity;
  if (mu > 0) tau = Math.sqrt((r2 * r) / mu) * Math.SQRT1_2;
  const dv2 = dvx * dvx + dvy * dvy + dvz * dvz;
  if (dv2 > 0) {
    let fb = r / Math.sqrt(dv2);
    if (mu > 0) {
      const xe = ((r * dv2) / mu) * eta;
      if (xe > 1) fb *= Math.sqrt(xe);
    }
    tau = Math.min(tau, fb);
  }
  return eta * tau;
}

// The stats line: the current step, and its share of the largest when shorter.
export function formatStep(dt, dtMax, units, adaptive) {
  const text = formatDuration(dt, units);
  if (!adaptive) return `${text} (fixed)`;
  const share = dt / dtMax;
  return share >= 0.999 ? `${text} (max)` : `${text} (${share >= 0.01 ? (100 * share).toFixed(0) : (100 * share).toPrecision(1)}% of max)`;
}

// The panel's "Adaptive step" checkbox (id adaptive) bound to ui.adaptive.
export function bindAdaptive(ui, input) {
  input.checked = ui.adaptive;
  input.addEventListener('change', () => (ui.adaptive = input.checked));
}
