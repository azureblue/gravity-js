// The hierarchical integrator (hierarchical Hamiltonian splitting, see
// src/integrator/hhs.hpp and docs/close-encounters.md) on the GPU.
//
// State: positions and velocities in 64-bit fixed point (shaders/fixed.wgsl),
// masses as floats; forces in float relative to each level's first member.
//
// Schedule. A base step evolves level 0 (all bodies) as evolve() in hhs.hpp:
// split into fast and slow members, kick, drift the slow ones, evolve the fast
// set by two half steps (recursively), kick. The first `levels` levels are
// encoded here as dispatches whose sizes the GPU decides (indirect dispatch: an
// empty level costs next to nothing, and nothing is read back); everything
// below runs in one dispatch of shaders/deep.wgsl, a single workgroup that
// recurses with an explicit stack. Level sets shrink several times per level
// (galaxy, 16K bodies: ~1300 at level 1, ~380 at 2, ~110 at 3), so the deep
// levels are small, and the levels above are worth spreading over the GPU.
// levels = 0: the deep kernel does all of it (small systems: one dispatch per
// batch of base steps).
//
// Every kernel runs the same per-member code in the same order, so the result
// doesn't depend on `levels` (bit for bit).
import { loadWGSL } from '../wgsl.js';
import { grownCapacity } from '../append.js';
import { BarnesHutSimulation } from '../bh/simulation.js';
import { radiusOf } from '../bodysoftening.js';

const KERNELS = ['gather', 'forces', 'slow', 'kick', 'split_count', 'split_top', 'split_scatter', 'deep', 'publish'];
// Level 0's tree (built with src/bh's kernels): 'auto' layouts, bound per kernel.
const TREE_KERNELS = ['tree_input', 'tree_forces', 'tree_mask', 'tree_slow'];
const WG = 256;
const MAXD = 64;
const MAX_DEPTH = 60; // deepest level the control buffer allows
const CTL_LEVELS = 0, CTL_BLOCKS = 256;
const ST_MAXSET = 0, ST_STEPS = 64, ST_DEEPEST = 128, ST_FAST = 129, ST_OVERFLOW = 130, STATS = 192;
const LEVEL_STRIDE = 256; // dynamic uniform offsets are multiples of 256
const BODY_BYTES = 64;
const STACK_FACTOR = 3; // stack slots per body: level sets shrink fast, the sum stays well below 2n

const S = GPUBufferUsage.STORAGE;
const DST = GPUBufferUsage.COPY_DST;
const SRC = GPUBufferUsage.COPY_SRC;

const TWO32 = 4294967296;

// A double as fixed point (units of 2^-44): [high 32 bits (signed), low 32 bits].
function toFix(v) {
  const s = v * 4096;
  let h = Math.floor(s);
  let lo = Math.round((s - h) * TWO32);
  if (lo >= TWO32) {
    h += 1;
    lo = 0;
  }
  return [h | 0, lo >>> 0];
}

function fromFix(h, lo) {
  return h / 4096 + lo / 17592186044416;
}

// dt as q 2^-s with q a 24-bit integer: the drift multiplies by q exactly.
export function quantizeStep(dt) {
  let s = 23 - Math.floor(Math.log2(dt));
  let q = Math.round(dt * 2 ** s);
  if (q >= 2 ** 24) {
    q = Math.round(q / 2);
    s -= 1;
  }
  return { q, s, dt: q / 2 ** s };
}

// Energy budget reference M^2 / R (hhs.hpp, energyScale).
export function energyScale(state, softening) {
  const { n, x, y, z, m } = state;
  let M = 0, cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < n; i++) {
    M += m[i];
    cx += m[i] * x[i];
    cy += m[i] * y[i];
    cz += m[i] * z[i];
  }
  if (!(M > 0)) return 0;
  cx /= M;
  cy /= M;
  cz /= M;
  let R = 0;
  for (let i = 0; i < n; i++) R += m[i] * Math.hypot(x[i] - cx, y[i] - cy, z[i] - cz);
  R = Math.max(R / M, softening);
  return R > 0 ? (M * M) / R : 0;
}

export class AdaptiveSimulation {
  static async create(device) {
    const code = {};
    await Promise.all([...KERNELS, ...TREE_KERNELS].map(async (k) => (code[k] = await loadWGSL(new URL(`./shaders/${k}.wgsl`, import.meta.url)))));
    return new AdaptiveSimulation(device, code, await BarnesHutSimulation.create(device));
  }

  constructor(device, code, tree) {
    this.device = device;
    this.tree = tree; // builds level 0's tree (its sort, radix tree, aggregation, ropes)
    this.treeMin = 2048; // level 0 uses the tree from this many bodies (and levels >= 1)
    this.count = 0;
    this.capacity = 0;
    this.current = 0;
    this.version = 0; // bumped when the draw buffers are replaced
    this.time = 0;
    this.scale = 0; // energy budget reference M^2 / R
    this.levels = 2; // levels encoded as separate dispatches (the rest: the deep kernel)
    // Level 0's forces from the end of the last step serve as the next step's
    // start forces (as within a batch) while nothing they depend on changed.
    this.forcesKey = null;

    const entry = (binding, type, extra = {}) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type, ...extra } });
    this.layout = device.createBindGroupLayout({
      entries: [
        entry(0, 'uniform'),
        entry(1, 'uniform', { hasDynamicOffset: true, minBindingSize: 16 }),
        entry(2, 'storage'),
        entry(3, 'storage'),
        entry(4, 'storage'),
        entry(5, 'storage'),
        entry(6, 'storage'),
      ],
    });
    // split_top also writes the dispatch args (binding 7); every other kernel has
    // them bound as indirect args only.
    this.topLayout = device.createBindGroupLayout({ entries: [
      entry(0, 'uniform'), entry(1, 'uniform', { hasDynamicOffset: true, minBindingSize: 16 }),
      entry(2, 'storage'), entry(3, 'storage'), entry(4, 'storage'), entry(5, 'storage'), entry(6, 'storage'), entry(7, 'storage')] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const topPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.topLayout] });
    const make = (name, constants) => device.createComputePipeline({
      label: `hhs ${name}`,
      layout: name === 'publish' || name.startsWith('tree_') ? 'auto' : name === 'split_top' ? topPipelineLayout : pipelineLayout,
      compute: { module: device.createShaderModule({ label: `hhs ${name}`, code: code[name] }), entryPoint: 'main', constants },
    });
    this.p = {};
    for (const k of [...KERNELS, ...TREE_KERNELS]) if (k !== 'kick') this.p[k] = make(k);
    this.p.kick = make('kick', { DRIFT: 0 });
    this.p.kickDrift = make('kick', { DRIFT: 1 });

    this.params = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | DST });
    this.levelUniforms = device.createBuffer({ size: LEVEL_STRIDE * MAXD, usage: GPUBufferUsage.UNIFORM | DST });
    const lu = new Uint32Array((LEVEL_STRIDE * MAXD) / 4);
    for (let d = 0; d < MAXD; d++) lu[(d * LEVEL_STRIDE) / 4] = d;
    device.queue.writeBuffer(this.levelUniforms, 0, lu);
    this.stats = device.createBuffer({ size: STATS * 4, usage: S | SRC | DST });
    this.countUniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | DST });
  }

  // Buffers for `capacity` bodies; the first `keep` bodies are copied over.
  allocate(capacity, keep = 0) {
    const d = this.device;
    const old = this.buffers;
    const cap = STACK_FACTOR * capacity;
    const ctlWords = CTL_BLOCKS + Math.ceil(capacity / WG) + 16;
    const b = {
      bodies: d.createBuffer({ label: 'hhs bodies', size: BODY_BYTES * capacity, usage: S | SRC | DST }),
      slotU: d.createBuffer({ label: 'hhs slotU', size: 16 * cap, usage: S | DST }),
      slotF: d.createBuffer({ label: 'hhs slotF', size: 64 * cap, usage: S }),
      ctl: d.createBuffer({ label: 'hhs ctl', size: 4 * ctlWords, usage: S | SRC | DST }),
      args: d.createBuffer({ label: 'hhs args', size: 32 * MAXD, usage: S | GPUBufferUsage.INDIRECT | DST }),
      drawPos: d.createBuffer({ label: 'hhs drawPos', size: 16 * capacity, usage: S | SRC | DST }),
      drawVel: d.createBuffer({ label: 'hhs drawVel', size: 16 * capacity, usage: S | SRC | DST }),
    };
    if (old && keep > 0) {
      const enc = d.createCommandEncoder();
      enc.copyBufferToBuffer(old.bodies, 0, b.bodies, 0, BODY_BYTES * keep);
      enc.copyBufferToBuffer(old.drawPos, 0, b.drawPos, 0, 16 * keep);
      enc.copyBufferToBuffer(old.drawVel, 0, b.drawVel, 0, 16 * keep);
      d.queue.submit([enc.finish()]);
    }
    if (old) for (const buf of Object.values(old)) buf.destroy();
    this.buffers = b;
    this.capacity = capacity;
    this.stackCap = cap;
    this.bindGroup = d.createBindGroup({
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.params } },
        { binding: 1, resource: { buffer: this.levelUniforms, size: 16 } },
        { binding: 2, resource: { buffer: b.bodies } },
        { binding: 3, resource: { buffer: b.slotU } },
        { binding: 4, resource: { buffer: b.slotF } },
        { binding: 5, resource: { buffer: b.ctl } },
        { binding: 6, resource: { buffer: this.stats } },
      ],
    });
    this.topGroup = d.createBindGroup({
      layout: this.topLayout,
      entries: [
        { binding: 0, resource: { buffer: this.params } },
        { binding: 1, resource: { buffer: this.levelUniforms, size: 16 } },
        { binding: 2, resource: { buffer: b.bodies } },
        { binding: 3, resource: { buffer: b.slotU } },
        { binding: 4, resource: { buffer: b.slotF } },
        { binding: 5, resource: { buffer: b.ctl } },
        { binding: 6, resource: { buffer: this.stats } },
        { binding: 7, resource: { buffer: b.args } },
      ],
    });
    this.publishGroup = d.createBindGroup({
      layout: this.p.publish.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.countUniform } },
        { binding: 1, resource: { buffer: b.bodies } },
        { binding: 2, resource: { buffer: b.drawPos } },
        { binding: 3, resource: { buffer: b.drawVel } },
      ],
    });
    this.posBuffers = [b.drawPos];
    this.velBuffer = b.drawVel;
    this.version++;

    const t = this.tree;
    t.destroyBuffers();
    t.allocate(capacity);
    const tb = t.buffers;
    // buffers for bindings first, first + 1, ...
    const group = (name, buffers, first = 0) => d.createBindGroup({
      layout: this.p[name].getBindGroupLayout(0),
      entries: buffers.map((buffer, i) => ({ binding: first + i, resource: { buffer } })),
    });
    this.treeGroups = {
      tree_input: group('tree_input', [b.ctl, b.slotF, tb.posA, tb.velA, t.boundsBuffer, tb.flags], 1),
      tree_forces: group('tree_forces', [this.params, b.ctl, tb.nodes, tb.ranges, tb.posB, tb.velB, b.slotF]),
      tree_mask: group('tree_mask', [b.ctl, b.slotU, tb.posB, tb.velB, tb.flags, b.slotF], 1),
      tree_slow: group('tree_slow', [this.params, b.ctl, tb.nodes, tb.ranges, tb.posB, b.slotU, b.slotF, tb.velB]),
    };
  }

  // Writes bodies [first, first + k): state in doubles ({x, y, z, vx, vy, vz, m}
  // arrays), the drawing type per body and the radii (planets, stars, black holes;
  // 0 for the rest: the per-body softening, physics.wgsl pairEps2).
  writeBodies(first, state, types, radii) {
    const k = state.x.length;
    const raw = new ArrayBuffer(BODY_BYTES * k);
    const i32 = new Int32Array(raw), u32 = new Uint32Array(raw), f32 = new Float32Array(raw);
    const draw = new Float32Array(4 * k);
    for (let i = 0; i < k; i++) {
      const o = 16 * i;
      const put = (at, v) => {
        const [h, lo] = toFix(v);
        i32[o + at] = h;
        u32[o + at + 4] = lo;
      };
      put(0, state.x[i]); put(1, state.y[i]); put(2, state.z[i]);
      put(8, state.vx[i]); put(9, state.vy[i]); put(10, state.vz[i]);
      f32[o + 3] = state.m[i];
      f32[o + 11] = radii[i]; // vHi.w
      draw[4 * i + 3] = types[i];
    }
    const q = this.device.queue;
    q.writeBuffer(this.buffers.bodies, BODY_BYTES * first, raw);
    q.writeBuffer(this.buffers.drawVel, 16 * first, draw);
    // Level 0 is every body in order.
    const ids = new Uint32Array(4 * k);
    for (let i = 0; i < k; i++) ids[4 * i] = first + i;
    q.writeBuffer(this.buffers.slotU, 16 * first, ids);
  }

  setCount(n) {
    this.count = n;
    this.forcesKey = null; // bodies changed: level 0's forces must be computed again
    const q = this.device.queue;
    q.writeBuffer(this.buffers.ctl, 4 * CTL_LEVELS, new Uint32Array([0, n, 0, 0]));
    q.writeBuffer(this.buffers.args, 0, new Uint32Array([Math.ceil(n / WG), 1, 1, 0, Math.ceil(n / (WG / 4)), 1, 1, 0]));
    q.writeBuffer(this.countUniform, 0, new Uint32Array([n, 0, 0, 0]));
    this.tree.setCount(n);
  }

  // pos: (x, y, z, m), vel: (vx, vy, vz, type) Float32Arrays, or `state` in doubles.
  // units: the scenario's (the radii of real bodies come from their masses in solar masses).
  load(pos, vel, { softening = 0.02, state = null, units } = {}) {
    state ??= floatState(pos, vel);
    const n = state.x.length;
    this.units = units;
    this.radii = radiiOf(pos, vel, n, units);
    this.allocate(grownCapacity(Math.max(n, 1)));
    this.writeBodies(0, state, typesOf(vel, n), this.radii);
    this.setCount(n);
    this.time = 0;
    this.scale = energyScale({ n, ...state }, softening);
    this.publishNow();
  }

  // New bodies (the tools): appended at the end; the energy scale is taken again
  // from the state (read back first).
  async append(pos, vel, softening) {
    const k = pos.length / 4;
    const n = this.count;
    if (n + k > this.capacity) this.allocate(grownCapacity(n + k, this.capacity), n);
    const radii = radiiOf(pos, vel, k, this.units);
    const all = new Float64Array(n + k);
    all.set(this.radii.subarray(0, n));
    all.set(radii, n);
    this.radii = all;
    this.writeBodies(n, floatState(pos, vel), typesOf(vel, k), radii);
    this.setCount(n + k);
    this.publishNow();
    const s = await this.readState();
    if (s.n === this.count) this.scale = energyScale(s, softening);
  }

  // Encodes `steps` base steps of dt (see the schedule above).
  // timestampWrites: for the step's compute pass (GPU timing), optional.
  step(encoder, { dt, G = 1, softening = 0.02, bodySoftening = 0, eta = 0.02, energyAcc = 1e-6, maxDepth = 40, theta = 0.5, leafSize = 1, steps = 1, timestampWrites }) {
    if (this.count === 0) return;
    const n = this.count;
    const st = quantizeStep(dt);
    const depth = Math.min(maxDepth, MAX_DEPTH);
    const levels = Math.min(this.levels, Math.max(depth, 1)); // fixed steps (depth 0): level 0 still spread over the GPU
    const useTree = levels >= 1 && n >= this.treeMin;
    // Level 0's start forces are those at the end of the last step if computed
    // the same way (and no body changed since: load and append clear the key).
    const key = [n, st.dt, G, softening, bodySoftening, eta, energyAcc, this.scale, theta, leafSize, depth, levels, useTree].join();
    const reuse = key === this.forcesKey;
    this.forcesKey = key;
    const buf = new ArrayBuffer(64);
    const f = new Float32Array(buf), u = new Uint32Array(buf);
    f[0] = G;
    f[1] = Math.max(softening * softening, 1e-12);
    f[2] = eta;
    f[3] = energyAcc > 0 ? energyAcc * this.scale : 0;
    u[4] = this.stackCap;
    u[5] = depth;
    u[6] = st.q;
    u[7] = st.s;
    f[8] = st.dt;
    u[9] = steps;
    u[10] = levels;
    f[11] = 1 / Math.max(theta, 0.05);
    u[12] = leafSize;
    f[13] = bodySoftening;
    this.device.queue.writeBuffer(this.params, 0, buf);
    if (useTree) this.tree.writeParams({ dt: st.dt, G, softening, theta, leafSize });

    // profile (tests): { querySet, names: [] }: every dispatch in its own pass
    // between two timestamps, its kernel name appended to names.
    const prof = this.profile;
    let pass = prof ? null : encoder.beginComputePass({ label: 'hhs step', timestampWrites });
    const timed = (name, fn) => {
      if (!prof) return fn();
      const k = prof.names.length;
      prof.names.push(name);
      pass = encoder.beginComputePass({ timestampWrites: { querySet: prof.querySet, beginningOfPassWriteIndex: 2 * k, endOfPassWriteIndex: 2 * k + 1 } });
      fn();
      pass.end();
    };
    const args = this.buffers.args;
    const at = (d) => [d * LEVEL_STRIDE];
    // args per depth: blocks of WG members, then of WG / 4 (forces, slow: 4 threads per member)
    const quarter = new Set(['forces', 'slow']);
    const indirect = (name, d, argsDepth = d) => timed(name, () => {
      pass.setPipeline(this.p[name]);
      pass.setBindGroup(0, this.bindGroup, at(d));
      pass.dispatchWorkgroupsIndirect(args, 32 * argsDepth + (quarter.has(name) ? 16 : 0));
    });
    const direct = (name, d) => timed(name, () => {
      pass.setPipeline(this.p[name]);
      pass.setBindGroup(0, name === 'split_top' ? this.topGroup : this.bindGroup, at(d));
      pass.dispatchWorkgroups(1);
    });
    const treeKernel = (name, groups) => timed(name, () => {
      pass.setPipeline(this.p[name]);
      pass.setBindGroup(0, this.treeGroups[name]);
      pass.dispatchWorkgroups(groups);
    });
    const bh = (name, groups) => timed(name, () => {
      pass.setPipeline(this.tree.p[name]);
      pass.setBindGroup(0, this.tree.bg[name]);
      pass.dispatchWorkgroups(groups);
    });
    const blocks = Math.ceil(n / WG);
    // Level 0 from its tree: forces and pair steps; the slow members' pull on the
    // fast ones from the same tree with the fast masses zeroed.
    const forces0 = () => {
      indirect('gather', 0);
      treeKernel('tree_input', blocks);
      timed('tree_build', () => this.tree.encodeTree(pass));
      treeKernel('tree_forces', Math.ceil(n / 64));
    };
    const slow0 = () => {
      treeKernel('tree_mask', blocks);
      bh('aggregate', blocks);
      bh('escape', Math.ceil((2 * n - 1) / WG));
      timed('tree_slow', () => {
        pass.setPipeline(this.p.tree_slow);
        pass.setBindGroup(0, this.treeGroups.tree_slow);
        pass.dispatchWorkgroupsIndirect(args, 32); // level 1, blocks of WG
      });
    };
    const evolve = (d, count) => {
      if (d === levels) {
        direct('deep', d);
        return;
      }
      const tree = d === 0 && useTree;
      const forces = () => {
        if (tree) return forces0();
        indirect('gather', d);
        indirect('forces', d);
      };
      const slow = () => (tree ? slow0() : indirect('slow', d, d + 1));
      if (!(d === 0 && reuse)) forces();
      for (let s = 0; s < count; s++) {
        indirect('split_count', d);
        direct('split_top', d);
        indirect('split_scatter', d);
        slow();
        indirect('kickDrift', d);
        evolve(d + 1, 2);
        forces();
        slow();
        indirect('kick', d);
      }
    };
    evolve(0, steps); // levels = 0: one dispatch of the deep kernel, which runs all `steps` itself
    if (!prof) pass.end();
    this.time += st.dt * steps;
    this.publish(encoder);
  }

  publish(encoder) {
    const pass = encoder.beginComputePass({ label: 'hhs publish' });
    pass.setPipeline(this.p.publish);
    pass.setBindGroup(0, this.publishGroup);
    pass.dispatchWorkgroups(Math.ceil(this.count / WG));
    pass.end();
  }

  publishNow() {
    if (this.count === 0) return;
    const enc = this.device.createCommandEncoder();
    this.publish(enc);
    this.device.queue.submit([enc.finish()]);
  }

  // The state in doubles (tests, energy).
  async readState() {
    const n = this.count;
    const staging = this.device.createBuffer({ size: Math.max(BODY_BYTES * n, 16), usage: GPUBufferUsage.MAP_READ | DST });
    const enc = this.device.createCommandEncoder();
    if (n > 0) enc.copyBufferToBuffer(this.buffers.bodies, 0, staging, 0, BODY_BYTES * n);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const raw = staging.getMappedRange();
    const i32 = new Int32Array(raw), u32 = new Uint32Array(raw), f32 = new Float32Array(raw);
    const s = { n, x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n), vx: new Float64Array(n), vy: new Float64Array(n), vz: new Float64Array(n), m: new Float64Array(n) };
    for (let i = 0; i < n; i++) {
      const o = 16 * i;
      s.x[i] = fromFix(i32[o], u32[o + 4]);
      s.y[i] = fromFix(i32[o + 1], u32[o + 5]);
      s.z[i] = fromFix(i32[o + 2], u32[o + 6]);
      s.m[i] = f32[o + 3];
      s.vx[i] = fromFix(i32[o + 8], u32[o + 12]);
      s.vy[i] = fromFix(i32[o + 9], u32[o + 13]);
      s.vz[i] = fromFix(i32[o + 10], u32[o + 14]);
    }
    staging.unmap();
    staging.destroy();
    return s;
  }

  // Level statistics since the last call: per depth the largest set and the
  // level steps, the deepest level, fast bodies, stack overflows.
  async readStats() {
    const staging = this.device.createBuffer({ size: STATS * 4, usage: GPUBufferUsage.MAP_READ | DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.stats, 0, staging, 0, STATS * 4);
    this.device.queue.submit([enc.finish()]);
    this.device.queue.writeBuffer(this.stats, 0, new Uint32Array(STATS));
    await staging.mapAsync(GPUMapMode.READ);
    const u = new Uint32Array(staging.getMappedRange()).slice();
    staging.unmap();
    staging.destroy();
    const deepest = u[ST_DEEPEST];
    return {
      deepest,
      maxSet: Array.from(u.subarray(ST_MAXSET, ST_MAXSET + deepest + 1)),
      levelSteps: Array.from(u.subarray(ST_STEPS, ST_STEPS + deepest + 1)),
      fast: u[ST_FAST],
      overflows: u[ST_OVERFLOW],
    };
  }
}

function floatState(pos, vel) {
  const n = pos.length / 4;
  const s = { x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n), vx: new Float64Array(n), vy: new Float64Array(n), vz: new Float64Array(n), m: new Float64Array(n) };
  for (let i = 0; i < n; i++) {
    s.x[i] = pos[4 * i]; s.y[i] = pos[4 * i + 1]; s.z[i] = pos[4 * i + 2]; s.m[i] = pos[4 * i + 3];
    s.vx[i] = vel[4 * i]; s.vy[i] = vel[4 * i + 1]; s.vz[i] = vel[4 * i + 2];
  }
  return s;
}

function radiiOf(pos, vel, n, units) {
  const r = new Float64Array(n);
  if (pos && vel && units) for (let i = 0; i < n; i++) r[i] = radiusOf(pos, vel, i, units);
  return r;
}

function typesOf(vel, n) {
  const t = new Float32Array(n);
  if (vel) for (let i = 0; i < n; i++) t[i] = vel[4 * i + 3];
  return t;
}
