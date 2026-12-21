import { loadWGSL, withConsts } from './wgsl.js';
import { grownCapacity, copyBodies, appendBodies, makeScratch } from './append.js';
import { StepControl } from './stepcontrol.js';
import { BodySoftening } from './bodysoftening.js';
import { compactSim } from './compact.js';

// Owns the body buffers and the gravity compute pipeline.
// Positions are ping-ponged (every invocation reads all positions, so we can't
// update them in place); velocities are only touched by their own invocation
// and are updated in place.
export class Simulation {
  static async create(device) {
    const [source, control, soft] = await Promise.all([
      loadWGSL(new URL('./shaders/allpairs.wgsl', import.meta.url)),
      StepControl.create(device),
      BodySoftening.create(device),
    ]);
    return new Simulation(device, source, control, soft);
  }

  constructor(device, source, control, soft) {
    this.device = device;
    this.source = source;
    this.control = control; // the step (adaptive or fixed) and the sim time
    this.soft = soft; // per-body softening of pairs of real bodies
    this.count = 0;
    this.heavy = 0; // number of bodies (stored first) that attract in "heavy only" mode
    this.current = 0; // index of the position buffer holding the latest state

    // Explicit layout so every kernel variant can share the same bind groups.
    this.bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bindGroupLayout] });
    this.pipelines = new Map();
    this.setKernel(256, 1);

    this.paramsBuffer = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.paramsData = new ArrayBuffer(32);
    this.paramsF32 = new Float32Array(this.paramsData);
    this.paramsU32 = new Uint32Array(this.paramsData);
  }

  // wg: workgroup size, bpt: bodies per thread. Pipelines are cached.
  setKernel(wg, bpt) {
    const key = `${wg}x${bpt}`;
    if (!this.pipelines.has(key)) {
      this.pipelines.set(
        key,
        this.device.createComputePipeline({
          label: `gravity ${key}`,
          layout: this.pipelineLayout,
          compute: {
            module: this.device.createShaderModule({
              label: `gravity ${key}`,
              // ~4 independent interactions in flight per thread.
              code: withConsts(this.source, { WG: wg, BPT: bpt, UNROLL: Math.max(1, 4 / bpt) }),
            }),
            entryPoint: 'main',
          },
        }),
      );
    }
    this.pipeline = this.pipelines.get(key);
    this.bodiesPerWorkgroup = wg * bpt;
  }

  // positions/velocities: Float32Array of length 4 * count.
  // heavy: how many leading bodies act as sources in "heavy only" mode.
  // dt: the largest step (the adaptive step starts at dt / 1024 and grows).
  load(positions, velocities, heavy = 0, dt = 0.001) {
    this.destroyBuffers();
    this.count = positions.length / 4;
    this.heavy = heavy;
    this.allocate(grownCapacity(this.count));
    this.device.queue.writeBuffer(this.posBuffers[0], 0, positions);
    this.device.queue.writeBuffer(this.velBuffer, 0, velocities);
    this.control.reset(positions, dt);
    this.soft.reset();
  }

  // Removes the bodies merged away (compact.js), keeping the heavy bodies first.
  compact() {
    const dt = this.control.values?.dtMax ?? 0.001;
    return compactSim(this, (pos, vel, heavy) => this.load(pos, vel, heavy, dt));
  }

  // Simulated time (read back from the GPU, a frame or so behind).
  get time() {
    return this.control.time;
  }

  // Buffers for `capacity` bodies; the state starts in posBuffers[0].
  allocate(capacity) {
    const device = this.device;
    this.capacity = capacity;
    const size = 16 * capacity;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.posBuffers = [0, 1].map((k) => device.createBuffer({ label: `pos${k}`, size, usage }));
    this.velBuffer = device.createBuffer({ label: 'vel', size, usage });
    this.bindGroups = [0, 1].map((k) =>
      device.createBindGroup({
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: this.paramsBuffer } },
          { binding: 1, resource: { buffer: this.posBuffers[k] } },
          { binding: 2, resource: { buffer: this.posBuffers[1 - k] } },
          { binding: 3, resource: { buffer: this.velBuffer } },
          { binding: 4, resource: { buffer: this.control.buffer } },
        ],
      }),
    );
    this.control.forget();
    this.current = 0;
    this.version = (this.version ?? 0) + 1; // renderer must rebind
  }

  // Adds bodies while running. Heavy ones (isHeavy(mass)) are kept among the
  // first `heavy` bodies so "heavy only" mode sees them as sources.
  append(pos, vel, isHeavy) {
    const k = pos.length / 4;
    if (this.count + k > this.capacity) {
      const old = { pos: this.posBuffers, vel: this.velBuffer, current: this.current };
      this.allocate(grownCapacity(this.count + k, this.capacity));
      copyBodies(this.device, [[old.pos[old.current], this.posBuffers[0]], [old.vel, this.velBuffer]], this.count);
      old.pos.forEach((b) => b.destroy());
      old.vel.destroy();
    }
    this.scratch ??= makeScratch(this.device);
    this.heavy = appendBodies(this.device, {
      posBuffers: [this.posBuffers[this.current]],
      velBuffer: this.velBuffer,
      count: this.count,
      heavy: this.heavy,
      pos,
      vel,
      isHeavy,
      scratch: this.scratch,
    });
    this.count += k;
    this.control.add(pos, this.count);
  }

  get positionBuffer() {
    return this.posBuffers[this.current];
  }

  // Number of attracting bodies for the given mode.
  sources(heavyOnly) {
    return heavyOnly && this.heavy > 0 ? this.heavy : this.count;
  }

  // Encodes `substeps` integration steps into one compute pass. Each step's dt is
  // chosen on the GPU (stepcontrol.js): opts.dt is the largest; eta, adaptive.
  step(encoder, opts, timestampWrites) {
    const { G, softening, substeps, heavyOnly } = opts;
    this.control.configure(opts);
    this.soft.configure({ ...opts, count: this.count, sources: this.sources(heavyOnly) });
    this.paramsF32[1] = G;
    this.paramsF32[2] = Math.max(softening * softening, 1e-12);
    this.paramsU32[3] = this.count;
    this.paramsU32[4] = this.sources(heavyOnly);
    this.device.queue.writeBuffer(this.paramsBuffer, 0, this.paramsData);

    const workgroups = Math.ceil(this.count / this.bodiesPerWorkgroup);
    const pass = encoder.beginComputePass({ label: 'gravity', timestampWrites });
    for (let s = 0; s < substeps; s++) {
      this.control.begin(pass, this.posBuffers[this.current], this.velBuffer);
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroups[this.current]);
      pass.dispatchWorkgroups(workgroups);
      this.soft.encode(pass, this.control.buffer, this.posBuffers[1 - this.current], this.velBuffer);
      this.control.finish(pass);
      this.current = 1 - this.current;
    }
    pass.end();
  }

  destroyBuffers() {
    this.posBuffers?.forEach((b) => b.destroy());
    this.velBuffer?.destroy();
  }
}
