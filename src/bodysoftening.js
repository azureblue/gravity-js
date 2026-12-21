import { loadWGSL, withConsts } from './wgsl.js';
import { REAL, bodyKind, bodyRadiusAU } from './bodies.js';
import { Settings } from './settings.js';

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
      entries: [{ type: 'uniform' }, ro, rw, rw, rw, rw, rw, rw, rw].map((buffer, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer })),
    });
    // find reads the grid as read-only (its own layout; see the shader)
    this.findLayout = device.createBindGroupLayout({
      entries: [{ type: 'uniform' }, ro, rw, rw, rw, rw, ro, rw, rw].map((buffer, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer })),
    });
    const module = device.createShaderModule({ label: 'body softening', code: withConsts(source, { WG, RMAX }) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const findLayout = device.createPipelineLayout({ bindGroupLayouts: [this.findLayout] });
    this.p = {};
    for (const entryPoint of ['collect', 'correct', 'refresh', 'absorber', 'merge', 'maxRadius', 'clearHeads', 'insert', 'find', 'prepare', 'append', 'apply', 'reset'])
      this.p[entryPoint] = device.createComputePipeline({
        label: `body softening ${entryPoint}`, layout: entryPoint === 'find' ? findLayout : layout, compute: { module, entryPoint },
      });
    this.params = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.list = device.createBuffer({ size: 48 * RMAX, usage: S });
    this.listCount = device.createBuffer({ size: 32, usage: S | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.readback = device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.data = new ArrayBuffer(48);
    this.merged = 0; // bodies absorbed since load or compaction (read back): dead, still in the buffers
    this.mergedEarlier = 0; // absorbed and already removed (compact.js)
    this.mergeList = device.createBuffer({ size: 8 * 4096, usage: S });
    this.bodyCap = 0; // per-body buffer (links: next in cell, absorber) and the hash grid: grown on demand
    this.hashSize = 0;
    this.readBusy = false;
    this.bindGroups = new Map();
    this.active = false;
    this.ensure(1);
  }

  // Per-body buffers for n bodies, and a hash grid of about 2n cells.
  ensure(n) {
    const want = Math.min(Math.max(1024, 2 ** Math.ceil(Math.log2(Math.max(2 * n, 1)))), 1 << 20);
    if (n <= this.bodyCap && want === this.hashSize) return;
    const S = GPUBufferUsage.STORAGE;
    if (n > this.bodyCap) {
      this.links?.destroy();
      this.bodyCap = Math.max(n, 2 * this.bodyCap, 1024);
      this.links = this.device.createBuffer({ label: 'contacts links', size: 8 * this.bodyCap, usage: S });
    }
    if (want !== this.hashSize) {
      this.heads?.destroy();
      this.hashSize = want;
      this.heads = this.device.createBuffer({ label: 'contacts grid', size: 4 * want, usage: S });
    }
    this.bindGroups.clear();
  }

  // ui: softening, bodySoftening (k), collisions (merge on contact: real bodies, and debris and
  // particles, see body_softening.wgsl), debrisSize, G; units; count, sources; hs: > 0 when the
  // solver uses the cubic spline with this support (TreePM).
  configure({ softening, bodySoftening, collisions, debrisSize = 100, debrisContact = 0.5, G, units, count, sources = count, hs = 0 }) {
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
    f[9] = debrisSize;
    f[10] = debrisContact;
    if (collisions) this.ensure(count);
    u[11] = this.hashSize || 1024;
    this.device.queue.writeBuffer(this.params, 0, this.data);
  }

  // The bind groups for the state in (pos, vel): [main, find's].
  bindGroup(clock, pos, vel) {
    const key = [clock, pos, vel];
    for (const [k, bg] of this.bindGroups) if (k.every((b, i) => b === key[i])) return bg;
    if (this.bindGroups.size > 8) this.bindGroups.clear();
    const entries = [this.params, clock, pos, vel, this.list, this.listCount, this.heads, this.links, this.mergeList]
      .map((buffer, binding) => ({ binding, resource: { buffer } }));
    const bg = [this.layout, this.findLayout].map((layout) => this.device.createBindGroup({ layout, entries }));
    this.bindGroups.set(key, bg);
    return bg;
  }

  // After the step's kick + drift (state in pos/vel; clock: the step control's buffer).
  encode(pass, clock, pos, vel) {
    if (!this.active) return;
    const [bg, findBg] = this.bindGroup(clock, pos, vel);
    pass.setBindGroup(0, bg);
    pass.setPipeline(this.p.collect);
    pass.dispatchWorkgroups(Math.ceil(this.count / WG));
    pass.setPipeline(this.p.correct);
    pass.dispatchWorkgroups(RMAX / 64);
    if (this.merging) {
      for (const k of ['refresh', 'absorber', 'merge']) {
        pass.setPipeline(this.p[k]);
        pass.dispatchWorkgroups(RMAX / 64);
      }
      // debris and particles: accretion into real bodies, debris coagulation
      const groups = Math.ceil(this.count / WG);
      for (const [k, x] of [['maxRadius', groups], ['clearHeads', Math.ceil(this.hashSize / WG)], ['insert', groups], ['find', groups], ['prepare', groups], ['append', groups], ['apply', 4096 / 64]]) {
        pass.setBindGroup(0, k === 'find' ? findBg : bg);
        pass.setPipeline(this.p[k]);
        pass.dispatchWorkgroups(x);
      }
    }
    pass.setPipeline(this.p.reset);
    pass.dispatchWorkgroups(1);
  }

  // Bodies merged since the start: those still in the buffers (merged, dead) and those already
  // removed (compact.js).
  get mergedTotal() {
    return this.mergedEarlier + this.merged;
  }

  // New bodies: the merge counter starts again.
  reset() {
    this.device.queue.writeBuffer(this.listCount, 0, new Uint32Array(8));
    this.merged = 0;
    this.mergedEarlier = 0;
    this.epoch = (this.epoch ?? 0) + 1;
  }

  // Stats: read the merge counter back (call after the frame's steps; then collect() after submit).
  request(encoder) {
    if (this.readBusy || !this.active) return;
    encoder.copyBufferToBuffer(this.listCount, 0, this.readback, 0, 32);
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
// debris: also check particles and debris this step (the CPU pages do it every few steps: at
// 65K bodies the grid search costs about as much as a step).
export function correctCpu(pos, vel, n, { softening, bodySoftening: k, collisions, debrisSize = 100, debrisContact = 0.5, G, units, dt, kick, debris = true }) {
  if (!(k > 0) && !collisions) return 0;
  const eps2 = Math.max(softening * softening, 1e-12);
  const real = [];
  for (let i = 0; i < n; i++) {
    const r = radiusOf(pos, vel, i, units);
    if (r > 0) real.push([i, r, pos[4 * i] - vel[4 * i] * dt, pos[4 * i + 1] - vel[4 * i + 1] * dt, pos[4 * i + 2] - vel[4 * i + 2] * dt]);
  }
  if (real.length >= 2 && k > 0) correctPairs(pos, vel, real, { k, eps2, G, dt, kick });
  if (!collisions) return 0;
  return (real.length >= 2 ? mergeCpu(pos, vel, real) : 0) + (debris ? mergeDebrisCpu(pos, vel, n, real, { debrisSize, debrisContact, units }) : 0);
}

// Debris and particles (body_softening.wgsl, "Debris and particles"): accretion into real bodies,
// debris coagulation through a hash grid. Returns the number of bodies merged away.
const ROCK_AU = 3.617e-3; // radius in AU of 1 solar mass at rock density
function mergeDebrisCpu(pos, vel, n, real, { debrisSize, debrisContact, units }) {
  const mUnit = units?.mass ?? 1, lAU = units?.lengthAU ?? 1;
  const rk = (debrisSize * debrisContact * ROCK_AU) / lAU; // the contact radius (debrisContact)
  const heavier = (a, b) => pos[4 * a + 3] > pos[4 * b + 3] || (pos[4 * a + 3] === pos[4 * b + 3] && a < b);
  // debris radii, and the largest
  const rad = new Float64Array(n);
  let maxR = 0, nd = 0;
  for (let i = 0; i < n; i++) {
    if (vel[4 * i + 3] > -0.5 && bodyKind(vel[4 * i + 3]) === 1 && pos[4 * i + 3] > 0) {
      rad[i] = rk * Math.cbrt(pos[4 * i + 3] * mUnit);
      if (rad[i] > maxR) maxR = rad[i];
      nd++;
    }
  }
  // the hash grid (as on the GPU: cells 4 × the largest radius, a linked list per cell)
  const cs = 4 * maxR;
  const H = 1 << Math.min(20, Math.max(10, Math.ceil(Math.log2(2 * nd + 1))));
  const head = new Int32Array(H).fill(-1), next = new Int32Array(n);
  const hash = (x, y, z) => (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & (H - 1);
  if (cs > 0) {
    for (let i = 0; i < n; i++) {
      if (!(rad[i] > 0)) continue;
      const h = hash(Math.floor(pos[4 * i] / cs), Math.floor(pos[4 * i + 1] / cs), Math.floor(pos[4 * i + 2] / cs));
      next[i] = head[h];
      head[h] = i;
    }
  }
  const live = real.filter(([i]) => pos[4 * i + 3] > 0);
  const realIdx = Int32Array.from(live, (r) => r[0]), realRad = Float64Array.from(live, (r) => r[1]);
  const nr = realIdx.length;
  const absorber = new Int32Array(n).fill(-1);
  const victims = [];
  for (let i = 0; i < n; i++) {
    const w = vel[4 * i + 3];
    if (w < -0.5 || w >= 1.5 || !(pos[4 * i + 3] > 0)) continue; // particles and debris only
    const x = pos[4 * i], y = pos[4 * i + 1], z = pos[4 * i + 2];
    const ri = rad[i];
    let best = -1;
    for (let r = 0; r < nr; r++) {
      const o = realIdx[r];
      const dx = pos[4 * o] - x, dy = pos[4 * o + 1] - y, dz = pos[4 * o + 2] - z, reach = realRad[r] + ri;
      if (dx * dx + dy * dy + dz * dz < reach * reach && (best < 0 || heavier(o, best))) best = o;
    }
    if (best < 0 && ri > 0) {
      // (the hash and "heavier" inlined: this runs for every debris body, every step)
      const reach0 = ri + maxR, mi = pos[4 * i + 3];
      const x0 = Math.floor((x - reach0) / cs), x1 = Math.floor((x + reach0) / cs);
      const y0 = Math.floor((y - reach0) / cs), y1 = Math.floor((y + reach0) / cs);
      const z0 = Math.floor((z - reach0) / cs), z1 = Math.floor((z + reach0) / cs);
      let bestM = 0;
      for (let gz = z0; gz <= z1; gz++)
        for (let gy = y0; gy <= y1; gy++)
          for (let gx = x0; gx <= x1; gx++) {
            const h = (Math.imul(gx, 73856093) ^ Math.imul(gy, 19349663) ^ Math.imul(gz, 83492791)) & (H - 1);
            for (let j = head[h], guard = 0; j >= 0 && guard < 64; j = next[j], guard++) { // at most 64 per cell (as on the GPU)
              const mj = pos[4 * j + 3];
              if (j === i || mj < mi || (mj === mi && j > i)) continue; // not heavier
              const dx = pos[4 * j] - x, dy = pos[4 * j + 1] - y, dz = pos[4 * j + 2] - z, reach = ri + rad[j];
              if (dx * dx + dy * dy + dz * dz >= reach * reach) continue;
              if (best < 0 || mj > bestM || (mj === bestM && j < best)) {
                best = j;
                bestM = mj;
              }
            }
          }
    }
    if (best >= 0) {
      absorber[i] = best;
      victims.push(i);
    }
  }
  // merges, by absorber; a victim whose absorber is absorbed itself waits a step
  const byAbsorber = new Map();
  for (const v of victims) {
    const a = absorber[v];
    if (absorber[a] >= 0) continue;
    let list = byAbsorber.get(a);
    if (!list) byAbsorber.set(a, (list = []));
    list.push(v);
  }
  let merged = 0;
  for (const [a, victims] of byAbsorber) {
    let m = pos[4 * a + 3];
    const ma = m;
    let kind = bodyKind(vel[4 * a + 3]);
    const mx = [0, 1, 2].map((c) => pos[4 * a + c] * m), mv = [0, 1, 2].map((c) => vel[4 * a + c] * m);
    for (const v of victims) {
      const mo = pos[4 * v + 3];
      m += mo;
      for (let c = 0; c < 3; c++) {
        mx[c] += pos[4 * v + c] * mo;
        mv[c] += vel[4 * v + c] * mo;
      }
      const ko = bodyKind(vel[4 * v + 3]);
      if (ko > kind && mo * 2 >= ma) kind = ko;
      pos[4 * v + 3] = 0;
      vel[4 * v] = vel[4 * v + 1] = vel[4 * v + 2] = 0;
      vel[4 * v + 3] = -1;
      merged++;
    }
    for (let c = 0; c < 3; c++) {
      pos[4 * a + c] = mx[c] / m;
      vel[4 * a + c] = mv[c] / m;
    }
    pos[4 * a + 3] = m;
    vel[4 * a + 3] = kind;
  }
  return merged;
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
