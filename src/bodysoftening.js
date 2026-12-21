import { loadWGSL, withConsts } from './wgsl.js';
import { REAL, bodyKind, bodyRadiusAU } from './bodies.js';

// Per-body softening of pairs of real bodies (planets, stars, black holes): see
// shaders/body_softening.wgsl. The GPU pages run it after each step's kick + drift;
// CpuBodySoftening does the same on the CPU pages.

const WG = 256;
const RMAX = 1024; // real bodies corrected (beyond: the rest keep the page's softening)

export class BodySoftening {
  static async create(device) {
    return new BodySoftening(device, await loadWGSL(new URL('./shaders/body_softening.wgsl', import.meta.url)));
  }

  constructor(device, source) {
    this.device = device;
    const S = GPUBufferUsage.STORAGE;
    const ro = { type: 'read-only-storage' }, rw = { type: 'storage' };
    this.layout = device.createBindGroupLayout({
      entries: [{ type: 'uniform' }, ro, rw, rw, rw, rw].map((buffer, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer })),
    });
    const module = device.createShaderModule({ label: 'body softening', code: withConsts(source, { WG, RMAX }) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    this.p = {};
    for (const entryPoint of ['collect', 'correct', 'reset'])
      this.p[entryPoint] = device.createComputePipeline({ label: `body softening ${entryPoint}`, layout, compute: { module, entryPoint } });
    this.params = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.list = device.createBuffer({ size: 48 * RMAX, usage: S });
    this.listCount = device.createBuffer({ size: 16, usage: S });
    this.data = new ArrayBuffer(32);
    this.bindGroups = new Map();
    this.active = false;
  }

  // ui: softening, bodySoftening (k), G; units; count, sources; hs: > 0 when the solver uses the
  // cubic spline with this support (TreePM). Off when k = 0.
  configure({ softening, bodySoftening, G, units, count, sources = count, hs = 0 }) {
    this.active = bodySoftening > 0 && count > 0;
    if (!this.active) return;
    this.count = count;
    const f = new Float32Array(this.data), u = new Uint32Array(this.data);
    f[0] = Math.max(softening * softening, 1e-12);
    f[1] = hs;
    f[2] = bodySoftening;
    f[3] = G;
    f[4] = units?.mass ?? 1;
    f[5] = units?.lengthAU ?? 1;
    u[6] = count;
    u[7] = sources;
    this.device.queue.writeBuffer(this.params, 0, this.data);
  }

  bindGroup(clock, pos, vel) {
    const key = [clock, pos, vel];
    for (const [k, bg] of this.bindGroups) if (k.every((b, i) => b === key[i])) return bg;
    if (this.bindGroups.size > 8) this.bindGroups.clear();
    const bg = this.device.createBindGroup({
      layout: this.layout,
      entries: [this.params, clock, pos, vel, this.list, this.listCount].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    this.bindGroups.set(key, bg);
    return bg;
  }

  // After the step's kick + drift (state in pos/vel; clock: the step control's buffer).
  encode(pass, clock, pos, vel) {
    if (!this.active) return;
    pass.setBindGroup(0, this.bindGroup(clock, pos, vel));
    pass.setPipeline(this.p.collect);
    pass.dispatchWorkgroups(Math.ceil(this.count / WG));
    pass.setPipeline(this.p.correct);
    pass.dispatchWorkgroups(RMAX / 64);
    pass.setPipeline(this.p.reset);
    pass.dispatchWorkgroups(1);
  }
}

// The pair softening² of two real bodies (radii in simulation units), or 0 when the
// page's softening applies.
function realEps2(ri, rj, k, eps2) {
  const e = k * Math.max(ri, rj);
  return e * e > eps2 ? e * e : 0;
}

// Radius in simulation units of body i (0: not a real body).
export function radiusOf(pos, vel, i, units) {
  const kind = bodyKind(vel[4 * i + 3]);
  if (kind < REAL || !(pos[4 * i + 3] > 0)) return 0;
  return bodyRadiusAU(kind, pos[4 * i + 3] * (units?.mass ?? 1)) / (units?.lengthAU ?? 1);
}

// The CPU pages: the same correction on the state arrays after a step (pos/vel: 4 floats
// per body, already kicked and drifted with dt and kick; G kick is the velocity factor).
export function correctCpu(pos, vel, n, { softening, bodySoftening: k, G, units, dt, kick }) {
  if (!(k > 0)) return;
  const eps2 = Math.max(softening * softening, 1e-12);
  const real = [];
  for (let i = 0; i < n; i++) {
    const r = radiusOf(pos, vel, i, units);
    if (r > 0) real.push([i, r, pos[4 * i] - vel[4 * i] * dt, pos[4 * i + 1] - vel[4 * i + 1] * dt, pos[4 * i + 2] - vel[4 * i + 2] * dt]);
  }
  if (real.length < 2) return;
  const dv = real.map(() => [0, 0, 0]);
  for (let a = 0; a < real.length; a++) {
    const [, ri, xi, yi, zi] = real[a];
    for (let b = 0; b < real.length; b++) {
      if (a === b) continue;
      const [j, rj, xj, yj, zj] = real[b];
      const e2 = realEps2(ri, rj, k, eps2);
      if (!e2) continue;
      const dx = xj - xi, dy = yj - yi, dz = zj - zi;
      const r2 = dx * dx + dy * dy + dz * dz;
      const s = pos[4 * j + 3] * ((r2 + e2) ** -1.5 - (r2 + eps2) ** -1.5) * G * kick;
      dv[a][0] += dx * s;
      dv[a][1] += dy * s;
      dv[a][2] += dz * s;
    }
  }
  real.forEach(([i], a) => {
    for (let c = 0; c < 3; c++) {
      vel[4 * i + c] += dv[a][c];
      pos[4 * i + c] += dv[a][c] * dt;
    }
  });
}
