import { loadWGSL, withConsts } from './wgsl.js';

// Owns the body buffers and the gravity compute pipeline.
// Positions are ping-ponged (every invocation reads all positions, so we can't
// update them in place); velocities are only touched by their own invocation
// and are updated in place.
export class Simulation {
  static async create(device) {
    return new Simulation(device, await loadWGSL(new URL('./shaders/allpairs.wgsl', import.meta.url)));
  }

  constructor(device, source) {
    this.device = device;
    this.source = source;
    this.count = 0;
    this.heavy = 0; // number of bodies (stored first) that attract in "heavy only" mode
    this.current = 0; // index of the position buffer holding the latest state
    this.time = 0;

    // Explicit layout so every kernel variant can share the same bind groups.
    this.bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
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
  load(positions, velocities, heavy = 0) {
    const device = this.device;
    this.destroyBuffers();

    this.count = positions.length / 4;
    this.heavy = heavy;
    const size = positions.byteLength;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;

    this.posBuffers = [0, 1].map((k) => device.createBuffer({ label: `pos${k}`, size, usage }));
    this.velBuffer = device.createBuffer({ label: 'vel', size, usage });
    device.queue.writeBuffer(this.posBuffers[0], 0, positions);
    device.queue.writeBuffer(this.posBuffers[1], 0, positions);
    device.queue.writeBuffer(this.velBuffer, 0, velocities);

    this.bindGroups = [0, 1].map((k) =>
      device.createBindGroup({
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: this.paramsBuffer } },
          { binding: 1, resource: { buffer: this.posBuffers[k] } },
          { binding: 2, resource: { buffer: this.posBuffers[1 - k] } },
          { binding: 3, resource: { buffer: this.velBuffer } },
        ],
      }),
    );
    this.current = 0;
    this.time = 0;
  }

  get positionBuffer() {
    return this.posBuffers[this.current];
  }

  // Number of attracting bodies for the given mode.
  sources(heavyOnly) {
    return heavyOnly && this.heavy > 0 ? this.heavy : this.count;
  }

  // Encodes `substeps` integration steps into one compute pass.
  step(encoder, { dt, G, softening, substeps, heavyOnly }, timestampWrites) {
    this.paramsF32[0] = dt;
    this.paramsF32[1] = G;
    this.paramsF32[2] = Math.max(softening * softening, 1e-12);
    this.paramsU32[3] = this.count;
    this.paramsU32[4] = this.sources(heavyOnly);
    this.device.queue.writeBuffer(this.paramsBuffer, 0, this.paramsData);

    const workgroups = Math.ceil(this.count / this.bodiesPerWorkgroup);
    const pass = encoder.beginComputePass({ label: 'gravity', timestampWrites });
    pass.setPipeline(this.pipeline);
    for (let s = 0; s < substeps; s++) {
      pass.setBindGroup(0, this.bindGroups[this.current]);
      pass.dispatchWorkgroups(workgroups);
      this.current = 1 - this.current;
    }
    pass.end();
    this.time += dt * substeps;
  }

  destroyBuffers() {
    this.posBuffers?.forEach((b) => b.destroy());
    this.velBuffer?.destroy();
  }
}
