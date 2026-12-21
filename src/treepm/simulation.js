import { BarnesHutSimulation } from '../bh/simulation.js';
import { ParticleMeshSimulation } from '../pm/simulation.js';
import { FORCE_WG, END } from '../bh/constants.js';
import { loadWGSL, withConsts } from '../wgsl.js';
import { compactSim } from '../compact.js';

const TABLE = 1024; // samples of the long-range force factor

const SPLIT_HEADER = 48; // bytes before the table in the Split uniform

// erf via Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7).
function erf(x) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-x * x);
  return x >= 0 ? y : -y;
}

// GADGET-2 cubic-spline softened force factor (a = m d f): Newtonian (1/r^3)
// beyond the support hs = 2.8 eps, where eps is the Plummer-equivalent softening.
export function splineFactor(r, hs) {
  if (r >= hs) return 1 / (r * r * r);
  const u = r / hs, h3 = hs * hs * hs;
  if (u < 0.5) return (10.666666667 + u * u * (32 * u - 38.4)) / h3;
  return (21.333333333 - 48 * u + 38.4 * u * u - 10.666666667 * u * u * u - 0.066666667 / (u * u * u)) / h3;
}

// Long-range (grid) force factor: (erf(u) - 2u/sqrt(pi) e^{-u^2}) / r^3, u = r / 2rs.
export function longFactor(r, rs) {
  const u = r / (2 * rs);
  if (u < 0.05) return (1.1283792 / (8 * rs * rs * rs)) * (2 / 3 - 0.4 * u * u); // series near 0
  return (erf(u) - 1.1283792 * u * Math.exp(-u * u)) / (r * r * r);
}

// TreePM: the Barnes–Hut tree (sorted bodies posB/velB, nodes, ropes) supplies
// the short-range force, the particle-mesh grid the long-range force.
// State lives in the tree's posA/velA, exactly like the Barnes–Hut page.
export class TreePMSimulation {
  static async create(device) {
    const [bh, pm, source] = await Promise.all([
      BarnesHutSimulation.create(device),
      ParticleMeshSimulation.create(device),
      loadWGSL(new URL('./shaders/short_range.wgsl', import.meta.url)),
    ]);
    return new TreePMSimulation(device, bh, pm, source);
  }

  constructor(device, bh, pm, source) {
    this.device = device;
    this.bh = bh;
    this.pm = pm;
    const code = withConsts(source, { TABLE, FORCE_WG, END });
    this.pipeline = device.createComputePipeline({
      label: 'treepm short range',
      layout: 'auto',
      compute: { module: device.createShaderModule({ label: 'treepm short range', code }), entryPoint: 'main' },
    });
    this.splitBuffer = device.createBuffer({ size: SPLIT_HEADER + 4 * TABLE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.splitData = new ArrayBuffer(SPLIT_HEADER + 4 * TABLE);
    this.current = 0;
  }

  get control() { return this.bh.control; } // the step (adaptive or fixed) and the sim time
  get soft() { return this.bh.soft; } // per-body softening and merging

  // Removes the bodies merged away (compact.js).
  compact() {
    const dt = this.control.values?.dtMax ?? 0.001;
    return compactSim(this, (pos, vel) =>
      this.load(pos, vel, { grid: this.grid, box: this.box, rsCells: this.rsCells, rcutFactor: this.rcutFactor, dt }));
  }
  get time() { return this.bh.control.time; }
  get count() { return this.bh.count; }
  get posBuffers() { return this.bh.posBuffers; }
  get velBuffer() { return this.bh.velBuffer; }
  get interactionsPerBody() { return this.bh.interactionsPerBody; }
  get G() { return this.pm.G; }
  get cellSize() { return this.pm.cellSize; }

  // grid: PM cells per side; box: { cx, cy, size }; rsCells: minimum split scale in cells.
  // dt: the largest step.
  load(positions, velocities, { grid = 256, box, rsCells = 1.25, rcutFactor = 5, dt = 0.001 }) {
    const bh = this.bh;
    bh.load(positions, velocities, dt);
    let total = 0;
    for (let i = 3; i < positions.length; i += 4) total += positions[i];
    this.totalMass = total;
    this.h = box.size / grid;
    this.rsCells = rsCells;
    this.rcutFactor = rcutFactor;
    this.box = box;
    this.grid = grid;
    this.rs = -1; // set by updateSplit()
    this.attachGrid();
  }

  // The grid deposits the sorted bodies the tree was built over (posB); the
  // short-range kernel reads the tree's buffers. Redone when they are reallocated.
  attachGrid() {
    const bh = this.bh;
    const rs = this.rs > 0 ? this.rs : this.rsCells * this.h;
    this.pm.attach(bh.buffers.posB, bh.count, this.totalMass, { G: this.grid, box: this.box, rs });
    const b = bh.buffers;
    const res = {
      0: bh.paramsBuffer, 1: b.posB, 2: b.velB, 3: b.nodes, 4: b.posA, 5: b.velA,
      6: bh.counterBuffer, 7: b.ranges, 8: this.splitBuffer, 9: this.pm.buffers.force, 10: bh.control.buffer,
    };
    this.bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: Object.entries(res).map(([k, r]) => ({ binding: Number(k), resource: { buffer: r } })),
    });
  }

  get version() {
    return this.bh.version;
  }

  // Adds bodies while running.
  append(pos, vel) {
    const before = this.bh.version;
    this.bh.append(pos, vel);
    let m = 0;
    for (let i = 3; i < pos.length; i += 4) m += pos[i];
    this.totalMass += m;
    if (this.bh.version !== before) this.attachGrid(); // tree buffers were reallocated
    else this.pm.attachedGrew(this.bh.count, m);
    this.rs = -1; // rewrite the split uniform (it holds the total mass)
  }

  // Split scale: rsCells cells, but large enough that the spline softening's
  // support (2.8 eps) fits inside the cutoff (see shaders/short_range.wgsl).
  updateSplit(softening) {
    const hs = 2.8 * softening;
    const rs = Math.max(this.rsCells * this.h, hs / this.rcutFactor);
    if (rs === this.rs && hs === this.hs) return;
    this.rs = rs;
    this.hs = hs;
    this.rcut = this.rcutFactor * rs;
    this.pm.rs = rs; // the Green's function is rebuilt when rs changes
    const box = this.box;
    const f = new Float32Array(this.splitData), u = new Uint32Array(this.splitData);
    f[0] = box.cx - box.size / 2;
    f[1] = box.cy - box.size / 2;
    f[2] = 1 / this.h;
    u[3] = this.grid;
    f[4] = 1 / (2 * rs);
    f[5] = this.rcut * this.rcut;
    f[6] = this.rcut;
    f[7] = this.totalMass;
    f[8] = box.cx;
    f[9] = box.cy;
    f[10] = (TABLE - 1) / (this.rcut * this.rcut);
    f[11] = hs;
    // Long-range factor L(r), sampled uniformly in r^2 (smooth over ~rs).
    const table = new Float32Array(this.splitData, SPLIT_HEADER, TABLE);
    for (let i = 0; i < TABLE; i++) table[i] = longFactor(Math.sqrt(i / f[10]), rs);
    this.device.queue.writeBuffer(this.splitBuffer, 0, this.splitData);
  }

  // timer pairs (first step of a frame): 0 tree, 1 PM deposit, 2 PM FFT + gradient, 3 short range + integrate.
  // leafSize: leaf-bucket size of the short-range walk (the page autotunes it).
  // Each step's dt is chosen on the GPU (stepcontrol.js): opts.dt is the largest; adaptive.
  step(encoder, opts, timer) {
    const { dt, G, softening, theta, substeps, leafSize = 4 } = opts;
    const bh = this.bh, pm = this.pm;
    this.updateSplit(softening);
    bh.writeParams({ dt, G, softening, theta, leafSize });
    bh.control.configure(opts);
    bh.soft.configure({ ...opts, count: bh.count, hs: this.hs }); // the short range uses the cubic spline
    const eps = pm.writeParams({ dt, G, softening });
    pm.encodeGreen(encoder, eps);
    encoder.clearBuffer(bh.counterBuffer);
    for (let s = 0; s < substeps; s++) {
      const tw = (k) => (s === 0 ? timer?.writes(2 * k, 2 * k + 1) : undefined);
      bh.clearTreeScratch(encoder);
      let pass = encoder.beginComputePass({ label: 'treepm tree', timestampWrites: tw(0) });
      bh.control.begin(pass, bh.buffers.posA, bh.buffers.velA);
      bh.encodeTree(pass);
      pass.end();
      pm.encodeSolve(encoder, (k) => tw(k + 1));
      pass = encoder.beginComputePass({ label: 'treepm short', timestampWrites: tw(3) });
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.dispatchWorkgroups(Math.ceil(bh.count / FORCE_WG));
      bh.soft.encode(pass, bh.control.buffer, bh.buffers.posA, bh.buffers.velA);
      bh.control.finish(pass);
      pass.end();
    }
    bh.lastSubsteps = substeps;
  }

  requestStats(encoder) { return this.bh.requestStats(encoder); }
  collectStats() { this.bh.collectStats(); }

  destroyBuffers() {
    this.pm.destroyBuffers();
    this.bh.destroyBuffers();
  }
}
