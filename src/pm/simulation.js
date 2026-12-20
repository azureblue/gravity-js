import { WG, makePmWGSL } from './shaders.js';

const S = GPUBufferUsage.STORAGE;
const DST = GPUBufferUsage.COPY_DST;
const SRC = GPUBufferUsage.COPY_SRC;

// 2D particle-mesh gravity. Bodies are never reordered and are updated in
// place (forces come from the grid, not from other bodies directly).
// Exposes the Renderer interface: posBuffers, current, velBuffer, count.
export class ParticleMeshSimulation {
  constructor(device) {
    this.device = device;
    this.count = 0;
    this.current = 0;
    this.time = 0;
    this.modules = new Map();
    this.paramsBuffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | DST });
    this.paramsData = new ArrayBuffer(64);
    this.f32 = new Float32Array(this.paramsData);
    this.u32 = new Uint32Array(this.paramsData);
  }

  pipelinesFor(G) {
    if (!this.modules.has(G)) {
      const module = this.device.createShaderModule({ label: `pm G=${G}`, code: makePmWGSL(G) });
      const p = {};
      for (const entry of ['deposit', 'rowsForward', 'transposeFwd', 'convolveT', 'transposeBack', 'rowsInverse', 'greenFill', 'greenRows', 'greenCols', 'gradient', 'integrate']) {
        p[entry] = this.device.createComputePipeline({ label: `pm ${entry}`, layout: 'auto', compute: { module, entryPoint: entry } });
      }
      this.modules.set(G, p);
    }
    return this.modules.get(G);
  }

  // box: { cx, cy, size } world square covered by the grid.
  // heavy: number of leading bodies handled by direct summation instead of the grid.
  load(positions, velocities, { G = 512, box, heavy = 0 }) {
    const device = this.device;
    this.destroyBuffers();
    const n = (this.count = positions.length / 4);
    this.G = G;
    this.N = 2 * G;
    this.box = box;
    this.p = this.pipelinesFor(G);

    this.heavy = heavy;
    let light = 0;
    for (let i = 4 * heavy + 3; i < positions.length; i += 4) light += positions[i];
    this.lightMass = Math.max(light, 1e-30);

    const buf = (label, size, usage = S) => device.createBuffer({ label, size, usage });
    const N = this.N;
    const b = (this.buffers = {
      pos: buf('pos', 16 * n, S | DST | SRC),
      vel: buf('vel', 16 * n, S | DST | SRC),
      mass: buf('mass', 4 * G * G, S | DST),
      work: buf('work', 8 * N * N),
      workT: buf('workT', 8 * N * G),
      green: buf('green', 8 * N * N),
      phi: buf('phi', 4 * G * G, S | SRC),
      force: buf('force', 8 * G * G),
      heavy: buf('heavy', Math.max(16, 16 * heavy), S | DST),
    });
    device.queue.writeBuffer(b.pos, 0, positions);
    device.queue.writeBuffer(b.vel, 0, velocities);
    this.posBuffers = [b.pos];
    this.velBuffer = b.vel;
    this.current = 0;
    this.time = 0;

    const bg = (name, res) =>
      device.createBindGroup({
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
      gradient: bg('gradient', { 0: P, 10: b.phi, 11: b.force }),
      integrate: bg('integrate', { 0: P, 2: b.vel, 3: b.pos, 12: b.force, 13: b.heavy }),
    };
    this.greenEps = -1; // force a Green's function rebuild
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
    this.device.queue.writeBuffer(this.paramsBuffer, 0, this.paramsData);
    return eps;
  }

  get cellSize() {
    return this.box.size / this.G;
  }

  // timer pairs (first step of a frame): 0 = deposit, 1 = FFT solve, 2 = forces + integrate.
  step(encoder, { dt, G, softening, substeps }, timer) {
    const eps = this.writeParams({ dt, G, softening });
    const N = this.N, Gn = this.G;
    const dispatch = (pass, name, x, y = 1) => {
      pass.setPipeline(this.p[name]);
      pass.setBindGroup(0, this.bg[name]);
      pass.dispatchWorkgroups(x, y);
    };

    if (eps !== this.greenEps) {
      // FFT of the softened 1/r kernel; depends only on grid, box and softening.
      const pass = encoder.beginComputePass({ label: 'pm green' });
      dispatch(pass, 'greenFill', Math.ceil((N * N) / WG));
      dispatch(pass, 'greenRows', N);
      dispatch(pass, 'greenCols', N);
      pass.end();
      this.greenEps = eps;
    }

    const blocks = Math.ceil(this.count / WG);
    for (let s = 0; s < substeps; s++) {
      const tw = (k) => (s === 0 ? timer?.writes(2 * k, 2 * k + 1) : undefined);
      encoder.clearBuffer(this.buffers.mass);
      let pass = encoder.beginComputePass({ label: 'pm deposit', timestampWrites: tw(0) });
      dispatch(pass, 'deposit', blocks);
      pass.end();
      pass = encoder.beginComputePass({ label: 'pm fft', timestampWrites: tw(1) });
      dispatch(pass, 'rowsForward', Gn);
      dispatch(pass, 'transposeFwd', N / 16, Gn / 16);
      dispatch(pass, 'convolveT', N);
      dispatch(pass, 'transposeBack', Gn / 16, N / 16);
      dispatch(pass, 'rowsInverse', Gn);
      pass.end();
      // Snapshot heavy positions: they are updated in place during integrate.
      if (this.heavy > 0) encoder.copyBufferToBuffer(this.buffers.pos, 0, this.buffers.heavy, 0, 16 * this.heavy);
      pass = encoder.beginComputePass({ label: 'pm forces', timestampWrites: tw(2) });
      dispatch(pass, 'gradient', Math.ceil((Gn * Gn) / WG));
      dispatch(pass, 'integrate', blocks);
      pass.end();
    }
    this.time += dt * substeps;
  }

  destroyBuffers() {
    if (this.buffers) Object.values(this.buffers).forEach((x) => x.destroy());
  }
}
