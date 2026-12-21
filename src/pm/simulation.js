import { loadWGSL, withConsts } from '../wgsl.js';
import { grownCapacity, copyBodies, appendBodies, makeScratch } from '../append.js';
import { StepControl } from '../stepcontrol.js';
import { BodySoftening } from '../bodysoftening.js';
import { compactSim } from '../compact.js';

const WG = 256; // workgroup size of the 1D kernels (and threads per FFT line)

const S = GPUBufferUsage.STORAGE;
const DST = GPUBufferUsage.COPY_DST;
const SRC = GPUBufferUsage.COPY_SRC;

// 2D particle-mesh gravity. Bodies are never reordered and are updated in
// place (forces come from the grid, not from other bodies directly).
// Exposes the Renderer interface: posBuffers, current, velBuffer, count.
export class ParticleMeshSimulation {
  static async create(device) {
    const [source, control, soft] = await Promise.all([
      loadWGSL(new URL('./shaders/pm.wgsl', import.meta.url)),
      StepControl.create(device),
      BodySoftening.create(device),
    ]);
    return new ParticleMeshSimulation(device, source, control, soft);
  }

  constructor(device, source, control, soft) {
    this.device = device;
    this.source = source; // shaders/pm.wgsl; specialized per grid size
    this.control = control; // the step (adaptive or fixed) and the sim time (own bodies only)
    this.soft = soft; // per-body softening of pairs of real bodies (own bodies only)
    this.count = 0;
    this.current = 0;
    this.modules = new Map();
    this.paramsBuffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | DST });
    this.paramsData = new ArrayBuffer(64);
    this.f32 = new Float32Array(this.paramsData);
    this.u32 = new Uint32Array(this.paramsData);
  }

  pipelinesFor(G) {
    if (!this.modules.has(G)) {
      const N = 2 * G;
      const code = withConsts(this.source, { G, N, LOGN: Math.log2(N), WG });
      const module = this.device.createShaderModule({ label: `pm G=${G}`, code });
      const p = {};
      for (const entry of ['deposit', 'rowsForward', 'transposeFwd', 'convolveT', 'transposeBack', 'rowsInverse', 'greenFill', 'greenRows', 'greenCols', 'greenDeconvolve', 'gradient', 'integrate']) {
        p[entry] = this.device.createComputePipeline({ label: `pm ${entry}`, layout: 'auto', compute: { module, entryPoint: entry } });
      }
      this.modules.set(G, p);
    }
    return this.modules.get(G);
  }

  // box: { cx, cy, size } world square covered by the grid.
  // heavy: number of leading bodies handled by direct summation instead of the grid.
  // dt: the largest step (the adaptive step starts at dt / 1024 and grows).
  load(positions, velocities, { G = 512, box, heavy = 0, dt = 0.001 }) {
    this.destroyBuffers();
    const n = positions.length / 4;
    let light = 0;
    for (let i = 4 * heavy + 3; i < positions.length; i += 4) light += positions[i];
    this.capacity = grownCapacity(n);
    const usage = S | DST | SRC;
    const pos = this.device.createBuffer({ label: 'pos', size: 16 * this.capacity, usage });
    const vel = this.device.createBuffer({ label: 'vel', size: 16 * this.capacity, usage });
    this.device.queue.writeBuffer(pos, 0, positions);
    this.device.queue.writeBuffer(vel, 0, velocities);
    this.ownsBodies = true;
    this.setup({ G, box, n, pos, vel, heavy, lightMass: light, rs: 0 });
    this.control.reset(positions, dt);
    this.soft.reset();
  }

  // Removes the bodies merged away (compact.js), keeping the heavy bodies first.
  compact() {
    const dt = this.control.values?.dtMax ?? 0.001;
    return compactSim(this, (pos, vel, heavy) => this.load(pos, vel, { G: this.G, box: this.box, heavy, dt }));
  }

  // Simulated time (read back from the GPU, a frame or so behind).
  get time() {
    return this.control.time;
  }

  // Use the grid as the long-range solver of another simulation (TreePM): deposit
  // from `pos` (n bodies, any order) and produce the force grid; no integration.
  attach(pos, n, totalMass, { G, box, rs }) {
    this.destroyBuffers();
    this.ownsBodies = false;
    this.setup({ G, box, n, pos, vel: null, heavy: 0, lightMass: totalMass, rs });
  }

  setup({ G, box, n, pos, vel, heavy, lightMass, rs }) {
    const device = this.device;
    this.count = n;
    this.G = G;
    this.N = 2 * G;
    this.box = box;
    this.rs = rs;
    this.p = this.pipelinesFor(G);
    this.heavy = heavy;
    this.lightMass = Math.max(lightMass, 1e-30);

    const buf = (label, size, usage = S) => device.createBuffer({ label, size, usage });
    const N = this.N;
    const b = (this.buffers = {
      pos,
      vel,
      mass: buf('mass', 4 * G * G, S | DST),
      work: buf('work', 8 * N * N),
      workT: buf('workT', 8 * N * G),
      green: buf('green', 8 * N * N),
      phi: buf('phi', 4 * G * G, S | SRC),
      force: buf('force', 8 * G * G),
      heavy: buf('heavy', Math.max(16, 16 * heavy), S | DST),
    });
    this.posBuffers = [pos];
    this.velBuffer = vel;
    this.current = 0;

    this.version = (this.version ?? 0) + 1; // renderer must rebind
    this.bindGroups();
    this.greenKey = null; // force a Green's function rebuild
  }

  bindGroups() {
    const b = this.buffers;
    const bg = (name, res) =>
      this.device.createBindGroup({
        layout: this.p[name].getBindGroupLayout(0),
        entries: Object.entries(res).map(([k, r]) => ({ binding: Number(k), resource: { buffer: r } })),
      });
    const P = this.paramsBuffer;
    this.bg = {
      deposit: bg('deposit', { 0: P, 1: b.pos, 4: b.mass }),
      rowsForward: bg('rowsForward', { 0: P, 5: b.mass, 6: b.work }),
      transposeFwd: bg('transposeFwd', { 6: b.work, 15: b.workT }),
      convolveT: bg('convolveT', { 8: b.green, 15: b.workT }),
      transposeBack: bg('transposeBack', { 6: b.work, 15: b.workT }),
      rowsInverse: bg('rowsInverse', { 6: b.work, 9: b.phi }),
      greenFill: bg('greenFill', { 0: P, 7: b.green }),
      greenRows: bg('greenRows', { 7: b.green }),
      greenCols: bg('greenCols', { 7: b.green }),
      greenDeconvolve: bg('greenDeconvolve', { 7: b.green }),
      gradient: bg('gradient', { 0: P, 10: b.phi, 11: b.force }),
    };
    if (b.vel) this.bg.integrate = bg('integrate', { 0: P, 2: b.vel, 3: b.pos, 12: b.force, 13: b.heavy, 16: this.control.buffer });
  }

  // Adds bodies while running (own bodies only). Heavy ones (isHeavy(mass)) stay
  // among the first `heavy` bodies, which are summed directly instead of gridded.
  append(pos, vel, isHeavy) {
    const k = pos.length / 4;
    const b = this.buffers;
    if (this.count + k > this.capacity) {
      this.capacity = grownCapacity(this.count + k, this.capacity);
      const usage = S | DST | SRC;
      const np = this.device.createBuffer({ label: 'pos', size: 16 * this.capacity, usage });
      const nv = this.device.createBuffer({ label: 'vel', size: 16 * this.capacity, usage });
      copyBodies(this.device, [[b.pos, np], [b.vel, nv]], this.count);
      b.pos.destroy();
      b.vel.destroy();
      b.pos = np;
      b.vel = nv;
      this.posBuffers = [np];
      this.velBuffer = nv;
      this.control.forget();
      this.version++;
    }
    this.scratch ??= makeScratch(this.device);
    const heavy = appendBodies(this.device, {
      posBuffers: [b.pos], velBuffer: b.vel, count: this.count, heavy: this.heavy, pos, vel, isHeavy, scratch: this.scratch,
    });
    for (let i = 0; i < k; i++) if (!(isHeavy && isHeavy(pos[4 * i + 3]))) this.lightMass += pos[4 * i + 3];
    if (heavy > this.heavy && 16 * heavy > b.heavy.size) {
      b.heavy.destroy();
      b.heavy = this.device.createBuffer({ label: 'heavy', size: 16 * grownCapacity(heavy, 16), usage: S | DST });
    }
    this.heavy = heavy;
    this.count += k;
    this.control.add(pos, this.count);
    this.bindGroups();
  }

  // Borrowed bodies (TreePM): the owner appended k bodies of total mass m.
  attachedGrew(n, addedMass) {
    this.count = n;
    this.lightMass += addedMass;
  }

  writeParams({ dt, G: gconst, softening }) {
    const { cx, cy, size } = this.box;
    const h = size / this.G;
    const eps = Math.max(softening, 1e-6);
    const massScale = (0.95 * 2 ** 32) / this.lightMass;
    const u = this.u32, f = this.f32;
    u[0] = this.count;
    u[1] = this.heavy;
    f[2] = cx - size / 2;
    f[3] = cy - size / 2;
    f[4] = h;
    f[5] = 1 / h;
    f[6] = dt;
    f[7] = gconst;
    f[8] = massScale;
    f[9] = 1 / massScale;
    f[10] = eps;
    f[11] = this.lightMass;
    f[12] = cx;
    f[13] = cy;
    f[14] = this.rs;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, this.paramsData);
    return eps;
  }

  get cellSize() {
    return this.box.size / this.G;
  }

  dispatch(pass, name, x, y = 1) {
    pass.setPipeline(this.p[name]);
    pass.setBindGroup(0, this.bg[name]);
    pass.dispatchWorkgroups(x, y);
  }

  // Rebuilds FFT(Green) if grid, softening or split scale changed. Call after writeParams.
  encodeGreen(encoder, eps) {
    const key = `${eps}/${this.rs}`;
    if (key === this.greenKey) return;
    const N = this.N;
    const pass = encoder.beginComputePass({ label: 'pm green' });
    this.dispatch(pass, 'greenFill', Math.ceil((N * N) / WG));
    this.dispatch(pass, 'greenRows', N);
    this.dispatch(pass, 'greenCols', N);
    if (this.rs > 0 && this.deconvolve !== false) this.dispatch(pass, 'greenDeconvolve', Math.ceil((N * N) / WG));
    pass.end();
    this.greenKey = key;
  }

  // Deposit + FFT solve + gradient: leaves the acceleration grid in buffers.force.
  // tw(k) gives timestampWrites for phase k (0 deposit, 1 FFT) or undefined;
  // the gradient is recorded into the FFT pass.
  encodeSolve(encoder, tw = () => undefined) {
    const N = this.N, Gn = this.G;
    encoder.clearBuffer(this.buffers.mass);
    let pass = encoder.beginComputePass({ label: 'pm deposit', timestampWrites: tw(0) });
    this.dispatch(pass, 'deposit', Math.ceil(this.count / WG));
    pass.end();
    pass = encoder.beginComputePass({ label: 'pm fft', timestampWrites: tw(1) });
    this.dispatch(pass, 'rowsForward', Gn);
    this.dispatch(pass, 'transposeFwd', N / 16, Gn / 16);
    this.dispatch(pass, 'convolveT', N);
    this.dispatch(pass, 'transposeBack', Gn / 16, N / 16);
    this.dispatch(pass, 'rowsInverse', Gn);
    this.dispatch(pass, 'gradient', Math.ceil((Gn * Gn) / WG));
    pass.end();
  }

  // timer pairs (first step of a frame): 0 = deposit, 1 = FFT solve, 2 = forces + integrate.
  // Each step's dt is chosen on the GPU (stepcontrol.js): opts.dt is the largest; adaptive.
  step(encoder, opts, timer) {
    const { dt, G, softening, substeps } = opts;
    const eps = this.writeParams({ dt, G, softening });
    this.control.configure(opts);
    // only the heavy bodies pull directly (the rest through the grid): softening = the kernel's eps
    this.soft.configure({ ...opts, softening: eps, count: this.count, sources: this.heavy });
    this.encodeGreen(encoder, eps);
    for (let s = 0; s < substeps; s++) {
      const tw = (k) => (s === 0 ? timer?.writes(2 * k, 2 * k + 1) : undefined);
      this.encodeSolve(encoder, tw);
      // Snapshot heavy positions: they are updated in place during integrate.
      if (this.heavy > 0) encoder.copyBufferToBuffer(this.buffers.pos, 0, this.buffers.heavy, 0, 16 * this.heavy);
      const pass = encoder.beginComputePass({ label: 'pm forces', timestampWrites: tw(2) });
      this.control.begin(pass, this.buffers.pos, this.buffers.vel);
      this.dispatch(pass, 'integrate', Math.ceil(this.count / WG));
      this.soft.encode(pass, this.control.buffer, this.buffers.pos, this.buffers.vel);
      this.control.finish(pass);
      pass.end();
    }
  }

  destroyBuffers() {
    if (!this.buffers) return;
    for (const [k, b] of Object.entries(this.buffers)) {
      if (!b) continue;
      if ((k === 'pos' || k === 'vel') && !this.ownsBodies) continue; // borrowed
      b.destroy();
    }
    this.buffers = null;
  }
}
