import { WG, FORCE_WG, RADIX_BITS, RADIX_PASSES, NODE_ATOMIC_STRIDE, SORT_BLOCK, WGSL_CONSTS } from './constants.js';
import { loadWGSL, withConsts } from '../wgsl.js';
import { grownCapacity, copyBodies, appendBodies } from '../append.js';
import { StepControl } from '../stepcontrol.js';
import { BodySoftening } from '../bodysoftening.js';
import { compactSim } from '../compact.js';

// Kernel name -> shaders/ file.
const KERNELS = {
  bounds: 'bounds.wgsl',
  morton: 'morton.wgsl',
  sortLocal: 'sort_local.wgsl',
  sortScan: 'sort_scan.wgsl',
  sortScatter: 'sort_scatter.wgsl',
  gather: 'gather.wgsl',
  build: 'build.wgsl',
  aggregate: 'aggregate.wgsl',
  escape: 'escape.wgsl',
  force: 'force_stack.wgsl',
  forceGroup: 'force_group.wgsl',
  forceRopes: 'force_ropes.wgsl',
};

const S = GPUBufferUsage.STORAGE;
const DST = GPUBufferUsage.COPY_DST;
const SRC = GPUBufferUsage.COPY_SRC;

// Barnes–Hut simulation, entirely on the GPU. The current state always lives
// in posA/velA (in Morton order of the previous step); each step sorts it into
// posB/velB, builds the tree over that, and integrates back into posA/velA.
// Exposes the same surface the Renderer needs: posBuffers, current, velBuffer, count.
export class BarnesHutSimulation {
  static async create(device) {
    const [entries, control, soft] = await Promise.all([
      Promise.all(Object.entries(KERNELS).map(async ([name, file]) =>
        [name, await loadWGSL(new URL(`./shaders/${file}`, import.meta.url))])),
      StepControl.create(device),
      BodySoftening.create(device),
    ]);
    return new BarnesHutSimulation(device, Object.fromEntries(entries), control, soft);
  }

  // code: kernel name -> WGSL source (see create()).
  constructor(device, code, control, soft) {
    this.device = device;
    this.control = control; // the step (adaptive or fixed) and the sim time
    this.soft = soft; // per-body softening of pairs of real bodies
    this.count = 0;
    this.current = 0;

    this.p = {};
    for (const [name, source] of Object.entries(code)) {
      this.p[name] = device.createComputePipeline({
        label: `bh ${name}`,
        layout: 'auto',
        compute: { module: device.createShaderModule({ label: `bh ${name}`, code: withConsts(source, WGSL_CONSTS) }), entryPoint: 'main' },
      });
    }

    this.paramsBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | DST });
    this.paramsData = new ArrayBuffer(32);
    this.paramsF32 = new Float32Array(this.paramsData);
    this.paramsU32 = new Uint32Array(this.paramsData);

    // One tiny uniform per radix pass holding its bit shift.
    this.passBuffers = [...Array(RADIX_PASSES).keys()].map((k) => {
      const b = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | DST });
      device.queue.writeBuffer(b, 0, new Uint32Array([k * RADIX_BITS, 0, 0, 0]));
      return b;
    });

    this.boundsBuffer = device.createBuffer({ size: 32, usage: S | DST });
    this.counterBuffer = device.createBuffer({ size: 16, usage: S | DST | SRC });
    this.counterReadback = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | DST });
    this.counterBusy = false;
    this.interactionsPerBody = 0;
  }

  // dt: the largest step (the adaptive step starts at dt / 1024 and grows).
  load(positions, velocities, dt = 0.001) {
    this.destroyBuffers();
    const n = positions.length / 4;
    this.setCount(n);
    this.allocate(grownCapacity(n));
    this.device.queue.writeBuffer(this.buffers.posA, 0, positions);
    this.device.queue.writeBuffer(this.buffers.velA, 0, velocities);
    this.control.reset(positions, dt);
    this.soft.reset();
  }

  // Removes the bodies merged away (compact.js).
  compact() {
    const dt = this.control.values?.dtMax ?? 0.001;
    return compactSim(this, (pos, vel) => this.load(pos, vel, dt));
  }

  // Simulated time (read back from the GPU, a frame or so behind).
  get time() {
    return this.control.time;
  }

  setCount(n) {
    this.count = n;
    this.numBlocks = Math.ceil(n / WG); // dispatch size of the per-body kernels
    this.sortBlocks = Math.ceil(n / SORT_BLOCK);
  }

  // Adds bodies while running (at the end of posA/velA; the next step sorts them in).
  append(pos, vel) {
    const k = pos.length / 4;
    if (this.count + k > this.capacity) {
      const old = this.buffers;
      this.allocate(grownCapacity(this.count + k, this.capacity));
      copyBodies(this.device, [[old.posA, this.buffers.posA], [old.velA, this.buffers.velA]], this.count);
      Object.values(old).forEach((b) => b.destroy());
    }
    appendBodies(this.device, { posBuffers: [this.buffers.posA], velBuffer: this.buffers.velA, count: this.count, pos, vel });
    this.setCount(this.count + k);
    this.control.add(pos, this.count);
  }

  // All per-body buffers for `capacity` bodies, and their bind groups.
  allocate(capacity) {
    const device = this.device;
    this.capacity = capacity;
    const n = capacity;
    const sortBlocks = Math.ceil(n / SORT_BLOCK);
    const internal = Math.max(n - 1, 1);
    const buf = (label, size, usage = S) => device.createBuffer({ label, size: Math.max(size, 16), usage });

    const b = (this.buffers = {
      posA: buf('posA', 16 * n, S | DST | SRC),
      velA: buf('velA', 16 * n, S | DST | SRC),
      posB: buf('posB', 16 * n),
      velB: buf('velB', 16 * n),
      keysA: buf('keysA', 4 * n),
      valsA: buf('valsA', 4 * n),
      keysB: buf('keysB', 4 * n),
      valsB: buf('valsB', 4 * n),
      rank: buf('rank', 4 * n),
      hist: buf('hist', 4 * 16 * sortBlocks),
      ranges: buf('ranges', 8 * internal),
      children: buf('children', 8 * internal),
      parent: buf('parent', 4 * (2 * n - 1)),
      flags: buf('flags', 4 * internal, S | DST),
      nodeData: buf('nodeData', 4 * NODE_ATOMIC_STRIDE * internal),
      // 2 vec4u per internal node, then leaf escapes (4 per vec4u)
      nodes: buf('nodes', 32 * internal + 16 * Math.ceil(n / 4)),
    });
    this.version = (this.version ?? 0) + 1; // renderer (and TreePM) must rebind

    // Renderer interface.
    this.posBuffers = [b.posA];
    this.velBuffer = b.velA;
    this.current = 0;

    const bg = (pipeline, resources) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: Object.entries(resources).map(([binding, r]) => ({
          binding: Number(binding),
          resource: { buffer: r },
        })),
      });
    const P = this.paramsBuffer;
    const C = this.control.buffer;
    this.control.forget();
    const keys = [b.keysA, b.keysB];
    const vals = [b.valsA, b.valsB];
    this.bg = {
      bounds: bg(this.p.bounds, { 0: P, 1: b.posA, 2: this.boundsBuffer }),
      morton: bg(this.p.morton, { 0: P, 1: b.posA, 2: this.boundsBuffer, 3: b.keysA, 4: b.valsA }),
      sortLocal: this.passBuffers.map((pass, k) =>
        bg(this.p.sortLocal, { 0: P, 1: pass, 2: keys[k & 1], 3: b.hist, 4: b.rank }),
      ),
      sortScan: bg(this.p.sortScan, { 0: P, 3: b.hist }),
      sortScatter: this.passBuffers.map((pass, k) =>
        bg(this.p.sortScatter, {
          0: P, 1: pass, 2: keys[k & 1], 3: b.hist, 4: b.rank, 5: vals[k & 1], 6: keys[1 - (k & 1)], 7: vals[1 - (k & 1)],
        }),
      ),
      // RADIX_PASSES is even, so the sorted result ends up back in keysA/valsA.
      gather: bg(this.p.gather, { 0: P, 1: b.valsA, 2: b.posA, 3: b.velA, 4: b.posB, 5: b.velB }),
      build: bg(this.p.build, { 0: P, 1: b.keysA, 2: b.children, 3: b.parent, 4: b.ranges }),
      escape: bg(this.p.escape, { 0: P, 1: b.children, 2: b.parent, 4: b.nodes }),
      aggregate: bg(this.p.aggregate, {
        0: P, 1: b.posB, 2: b.children, 3: b.parent, 4: b.flags, 5: b.nodeData, 6: b.nodes,
      }),
      force: bg(this.p.force, {
        0: P, 1: b.posB, 2: b.velB, 3: b.nodes, 4: b.posA, 5: b.velA, 6: this.counterBuffer, 10: C,
      }),
      forceRopes: bg(this.p.forceRopes, {
        0: P, 1: b.posB, 2: b.velB, 3: b.nodes, 4: b.posA, 5: b.velA, 6: this.counterBuffer, 7: b.ranges, 10: C,
      }),
      forceGroup: bg(this.p.forceGroup, {
        0: P, 1: b.posB, 2: b.velB, 3: b.nodes, 4: b.posA, 5: b.velA, 6: this.counterBuffer, 10: C,
      }),
    };
  }

  writeParams({ dt, G, softening, theta, leafSize = 8 }) {
    this.paramsU32[0] = this.count;
    this.paramsU32[1] = this.numBlocks;
    this.paramsF32[2] = dt;
    this.paramsF32[3] = G;
    this.paramsF32[4] = Math.max(softening * softening, 1e-12);
    this.paramsF32[5] = 1 / Math.max(theta, 0.05);
    this.paramsU32[6] = leafSize;
    this.paramsU32[7] = this.sortBlocks;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, this.paramsData);
  }

  // Records the tree build into `pass`: sorts posA/velA into posB/velB (Morton
  // order) and builds the tree over posB (nodes incl. escapes, ranges). The caller
  // must clear boundsBuffer and buffers.flags before the pass.
  encodeTree(pass) {
    const n = this.count;
    const blocks = this.numBlocks;
    const run = (name, group, count) => {
      pass.setPipeline(this.p[name]);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(count);
    };
    run('bounds', this.bg.bounds, blocks);
    run('morton', this.bg.morton, blocks);
    for (let k = 0; k < RADIX_PASSES; k++) {
      run('sortLocal', this.bg.sortLocal[k], this.sortBlocks);
      run('sortScan', this.bg.sortScan, 1);
      run('sortScatter', this.bg.sortScatter[k], this.sortBlocks);
    }
    run('gather', this.bg.gather, blocks);
    run('build', this.bg.build, Math.max(1, Math.ceil((n - 1) / WG)));
    run('aggregate', this.bg.aggregate, blocks);
    run('escape', this.bg.escape, Math.ceil((2 * n - 1) / WG));
  }

  clearTreeScratch(encoder) {
    encoder.clearBuffer(this.boundsBuffer);
    encoder.clearBuffer(this.buffers.flags);
  }

  // Encodes `substeps` Barnes–Hut steps. Each step is two compute passes
  // (tree, force) so the first step's phases can be timed separately.
  // timer pairs: 0 = tree build (with choosing the step), 1 = force (first step only).
  // Each step's dt is chosen on the GPU (stepcontrol.js): opts.dt is the largest; adaptive.
  step(encoder, opts, timer) {
    const { dt, G, softening, theta, substeps, traversal = 'ropes', leafSize = 8 } = opts;
    const n = this.count;
    this.writeParams({ dt, G, softening, theta, leafSize });
    this.control.configure(opts);
    this.soft.configure({ ...opts, count: n });
    encoder.clearBuffer(this.counterBuffer);
    for (let s = 0; s < substeps; s++) {
      this.clearTreeScratch(encoder);
      const tree = encoder.beginComputePass({ label: 'bh tree', timestampWrites: s === 0 ? timer?.writes(0, 1) : undefined });
      this.control.begin(tree, this.buffers.posA, this.buffers.velA);
      this.encodeTree(tree);
      tree.end();

      const force = encoder.beginComputePass({ label: 'bh force', timestampWrites: s === 0 ? timer?.writes(2, 3) : undefined });
      // 'ropes': stackless per-body walk with leaf buckets; 'stack': per-body walk
      // with a private stack; 'group': each workgroup walks the tree together.
      const kind = { ropes: 'forceRopes', stack: 'force', body: 'force', group: 'forceGroup' }[traversal];
      force.setPipeline(this.p[kind]);
      force.setBindGroup(0, this.bg[kind]);
      force.dispatchWorkgroups(Math.ceil(n / FORCE_WG));
      this.soft.encode(force, this.control.buffer, this.buffers.posA, this.buffers.velA);
      this.control.finish(force);
      force.end();
    }
    this.lastSubsteps = substeps;
  }

  // Copy the interaction counter for reading (call once per frame after step()).
  requestStats(encoder) {
    if (this.counterBusy || !this.lastSubsteps) return false;
    encoder.copyBufferToBuffer(this.counterBuffer, 0, this.counterReadback, 0, 16);
    this.statsPending = this.lastSubsteps;
    return true;
  }

  // Call after submit if requestStats() returned true.
  collectStats() {
    const steps = this.statsPending;
    const n = this.count;
    this.counterBusy = true;
    this.counterReadback.mapAsync(GPUMapMode.READ).then(() => {
      const c = new Uint32Array(this.counterReadback.getMappedRange())[0];
      this.counterReadback.unmap();
      this.counterBusy = false;
      if (n === this.count) this.interactionsPerBody = (c * 64) / (steps * n);
    });
  }

  destroyBuffers() {
    if (this.buffers) Object.values(this.buffers).forEach((x) => x.destroy());
  }
}
