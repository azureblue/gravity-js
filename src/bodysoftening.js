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
    for (const entryPoint of ['collect', 'correct', 'refresh', 'absorber', 'merge', 'reset'])
      this.p[entryPoint] = device.createComputePipeline({ label: `body softening ${entryPoint}`, layout, compute: { module, entryPoint } });
    this.params = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.list = device.createBuffer({ size: 48 * RMAX, usage: S });
    this.listCount = device.createBuffer({ size: 16, usage: S | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.readback = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.data = new ArrayBuffer(48);
    this.merged = 0; // bodies absorbed since load (read back)
    this.readBusy = false;
    this.bindGroups = new Map();
    this.active = false;
  }

  // ui: softening, bodySoftening (k), collisions (merge on contact), G; units; count, sources; hs: > 0
  // when the solver uses the cubic spline with this support (TreePM).
  configure({ softening, bodySoftening, collisions, G, units, count, sources = count, hs = 0 }) {
    this.active = (bodySoftening > 0 || !!collisions) && count > 0;
    this.merging = !!collisions;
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
    u[8] = collisions ? 1 : 0;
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
    if (this.merging) {
      for (const k of ['refresh', 'absorber', 'merge']) {
        pass.setPipeline(this.p[k]);
        pass.dispatchWorkgroups(RMAX / 64);
      }
    }
    pass.setPipeline(this.p.reset);
    pass.dispatchWorkgroups(1);
  }

  // New bodies: the merge counter starts again.
  reset() {
    this.device.queue.writeBuffer(this.listCount, 0, new Uint32Array(4));
    this.merged = 0;
    this.epoch = (this.epoch ?? 0) + 1;
  }

  // Stats: read the merge counter back (call after the frame's steps; then collect() after submit).
  request(encoder) {
    if (this.readBusy || !this.active) return;
    encoder.copyBufferToBuffer(this.listCount, 0, this.readback, 0, 16);
    this.readPending = true;
  }
  collect() {
    if (!this.readPending) return;
    this.readPending = false;
    this.readBusy = true;
    const epoch = this.epoch;
    this.readback.mapAsync(GPUMapMode.READ).then(() => {
      const u = new Uint32Array(this.readback.getMappedRange().slice(0));
      this.readback.unmap();
      this.readBusy = false;
      if (epoch === this.epoch) this.merged = u[1];
    });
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

// The CPU pages: the same correction (and merging) on the state arrays after a step
// (pos/vel: 4 floats per body, already kicked and drifted with dt and kick; G kick is the
// velocity factor). Returns the number of bodies merged away.
export function correctCpu(pos, vel, n, { softening, bodySoftening: k, collisions, G, units, dt, kick }) {
  if (!(k > 0) && !collisions) return 0;
  const eps2 = Math.max(softening * softening, 1e-12);
  const real = [];
  for (let i = 0; i < n; i++) {
    const r = radiusOf(pos, vel, i, units);
    if (r > 0) real.push([i, r, pos[4 * i] - vel[4 * i] * dt, pos[4 * i + 1] - vel[4 * i + 1] * dt, pos[4 * i + 2] - vel[4 * i + 2] * dt]);
  }
  if (real.length < 2) return 0;
  if (k > 0) correctPairs(pos, vel, real, { k, eps2, G, dt, kick });
  return collisions ? mergeCpu(pos, vel, real) : 0;
}

function correctPairs(pos, vel, real, { k, eps2, G, dt, kick }) {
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

// Merging (body_softening.wgsl's absorber + merge): real = [index, true radius, ...] at the step's end.
function mergeCpu(pos, vel, real) {
  const R = real.length;
  const heavier = (a, b) => {
    const ma = pos[4 * real[a][0] + 3], mb = pos[4 * real[b][0] + 3];
    return ma > mb || (ma === mb && real[a][0] < real[b][0]);
  };
  const absorber = new Int32Array(R).fill(-1);
  for (let t = 0; t < R; t++) {
    const i = real[t][0];
    for (let j = 0; j < R; j++) {
      if (j === t || !heavier(j, t)) continue;
      const o = real[j][0];
      const dx = pos[4 * o] - pos[4 * i], dy = pos[4 * o + 1] - pos[4 * i + 1], dz = pos[4 * o + 2] - pos[4 * i + 2];
      const reach = real[t][1] + real[j][1];
      if (dx * dx + dy * dy + dz * dz >= reach * reach) continue;
      if (absorber[t] < 0 || heavier(j, absorber[t])) absorber[t] = j;
    }
  }
  let merged = 0;
  for (let t = 0; t < R; t++) {
    if (absorber[t] >= 0) continue; // absorbed (or waiting)
    const i = real[t][0];
    let m = pos[4 * i + 3];
    const heaviest = m;
    let kind = bodyKind(vel[4 * i + 3]);
    const mx = [0, 1, 2].map((c) => pos[4 * i + c] * m), mv = [0, 1, 2].map((c) => vel[4 * i + c] * m);
    let any = false;
    for (let j = 0; j < R; j++) {
      if (absorber[j] !== t) continue;
      const o = real[j][0], mo = pos[4 * o + 3];
      any = true;
      m += mo;
      for (let c = 0; c < 3; c++) {
        mx[c] += pos[4 * o + c] * mo;
        mv[c] += vel[4 * o + c] * mo;
      }
      const ko = bodyKind(vel[4 * o + 3]);
      if (ko > kind && mo * 2 >= heaviest) kind = ko;
    }
    if (!any) continue;
    for (let c = 0; c < 3; c++) {
      pos[4 * i + c] = mx[c] / m;
      vel[4 * i + c] = mv[c] / m;
    }
    pos[4 * i + 3] = m;
    vel[4 * i + 3] = kind;
  }
  // the absorbed: dead (mass 0, type -1), unless their absorber was itself absorbed (next step)
  for (let t = 0; t < R; t++) {
    const a = absorber[t];
    if (a < 0 || absorber[a] >= 0) continue;
    const o = real[t][0];
    pos[4 * o + 3] = 0;
    vel[4 * o] = vel[4 * o + 1] = vel[4 * o + 2] = 0;
    vel[4 * o + 3] = -1;
    merged++;
  }
  return merged;
}
