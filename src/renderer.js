import { loadWGSL } from './wgsl.js';
import { Settings } from './settings.js';

const HDR_FORMAT = 'rgba16float';

// Draws particles additively into an HDR texture, optionally fading the
// previous frame for trails, then tonemaps to the canvas.
// Camera-agnostic: it only needs a viewProj matrix and the projection scale,
// so a 3D perspective camera can drop in later.
export class Renderer {
  static async create(device, context, canvasFormat) {
    const url = (f) => new URL(`./shaders/${f}`, import.meta.url);
    const [particles, fade, tonemap] = await Promise.all(['particles.wgsl', 'fade.wgsl', 'tonemap.wgsl'].map((f) => loadWGSL(url(f))));
    return new Renderer(device, context, canvasFormat, { particles, fade, tonemap });
  }

  constructor(device, context, canvasFormat, code) {
    this.device = device;
    this.context = context;
    this.canvasFormat = canvasFormat;

    const additive = {
      color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
    };
    const particleModule = device.createShaderModule({ label: 'particles', code: code.particles });
    this.particlePipeline = device.createRenderPipeline({
      label: 'particles',
      layout: 'auto',
      vertex: { module: particleModule, entryPoint: 'vs' },
      fragment: {
        module: particleModule,
        entryPoint: 'fs',
        targets: [{ format: HDR_FORMAT, blend: additive }],
      },
      primitive: { topology: 'triangle-strip' },
    });

    const fadeModule = device.createShaderModule({ label: 'fade', code: code.fade });
    const fadeBlend = {
      color: { srcFactor: 'zero', dstFactor: 'constant', operation: 'add' },
      alpha: { srcFactor: 'zero', dstFactor: 'constant', operation: 'add' },
    };
    this.fadePipeline = device.createRenderPipeline({
      label: 'fade',
      layout: 'auto',
      vertex: { module: fadeModule, entryPoint: 'vs' },
      fragment: {
        module: fadeModule,
        entryPoint: 'fs',
        targets: [{ format: HDR_FORMAT, blend: fadeBlend }],
      },
    });

    const tonemapModule = device.createShaderModule({ label: 'tonemap', code: code.tonemap });
    this.tonemapPipeline = device.createRenderPipeline({
      label: 'tonemap',
      layout: 'auto',
      vertex: { module: tonemapModule, entryPoint: 'vs' },
      fragment: { module: tonemapModule, entryPoint: 'fs', targets: [{ format: canvasFormat }] },
    });

    this.cameraBuffer = device.createBuffer({
      size: 128,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.cameraData = new Float32Array(32);

    this.exposureBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.exposureBuffer, 0, new Float32Array([1, 0, 0, 0]));

    this.width = 0;
    this.height = 0;
  }

  // Call after Simulation.load(): one bind group per ping-pong position buffer.
  bindSimulation(sim) {
    const layout = this.particlePipeline.getBindGroupLayout(0);
    this.particleBindGroups = sim.posBuffers.map((posBuffer) =>
      this.device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: { buffer: this.cameraBuffer } },
          { binding: 1, resource: { buffer: posBuffer } },
          { binding: 2, resource: { buffer: sim.velBuffer } },
        ],
      }),
    );
    this.clearNextFrame = true;
  }

  resize(width, height) {
    if (width === this.width && height === this.height) return;
    this.width = width;
    this.height = height;
    this.hdrTexture?.destroy();
    this.hdrTexture = this.device.createTexture({
      size: [width, height],
      format: HDR_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.hdrView = this.hdrTexture.createView();
    this.tonemapBindGroup = this.device.createBindGroup({
      layout: this.tonemapPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.hdrView },
        { binding: 1, resource: { buffer: this.exposureBuffer } },
      ],
    });
  }

  // camera: { viewProj: Float32Array(16), projScale: [sx, sy] }
  // opts: { radius, minPixels, brightness, speedScale, massRef, sizeScale, units?, trails, trailFade, timer?, timerPair? (default 1) }
  // units: the scenario's units (src/units.js; default: AU and solar masses)
  render(encoder, sim, camera, opts) {
    const d = this.cameraData;
    d.set(camera.viewProj, 0);
    d[16] = camera.projScale[0];
    d[17] = camera.projScale[1];
    d[18] = this.width;
    d[19] = this.height;
    d[20] = opts.radius;
    d[21] = opts.minPixels;
    d[22] = opts.brightness;
    d[23] = opts.speedScale;
    d[24] = opts.massRef;
    d[25] = opts.sizeScale ?? 1; // exaggeration of physical radii (planets, stars, black holes)
    d[26] = opts.units?.mass ?? 1; // solar masses per mass unit
    d[27] = opts.units?.lengthAU ?? 1; // AU per length unit
    d[28] = Settings.physics.debrisPlanetMass; // debris grows into a planet's look toward this mass
    this.device.queue.writeBuffer(this.cameraBuffer, 0, d);

    const keep = opts.trails && !this.clearNextFrame;
    this.clearNextFrame = false;
    const pass = encoder.beginRenderPass({
      timestampWrites: opts.timer?.writes(2 * (opts.timerPair ?? 1), undefined),
      colorAttachments: [
        {
          view: this.hdrView,
          clearValue: [0, 0, 0, 1],
          loadOp: keep ? 'load' : 'clear',
          storeOp: 'store',
        },
      ],
    });
    if (keep) {
      const f = opts.trailFade;
      pass.setPipeline(this.fadePipeline);
      pass.setBlendConstant([f, f, f, f]);
      pass.draw(3);
    }
    pass.setPipeline(this.particlePipeline);
    pass.setBindGroup(0, this.particleBindGroups[sim.current]);
    pass.draw(4, sim.count);
    pass.end();

    const out = encoder.beginRenderPass({
      timestampWrites: opts.timer?.writes(undefined, 2 * (opts.timerPair ?? 1) + 1),
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: [0, 0, 0, 1],
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    out.setPipeline(this.tonemapPipeline);
    out.setBindGroup(0, this.tonemapBindGroup);
    out.draw(3);
    out.end();
  }
}
