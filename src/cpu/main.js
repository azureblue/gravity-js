// All-pairs gravity on the CPU: a WebAssembly SIMD kernel (src/cpu/nbody.cpp)
// running in Web Workers, one slice of the bodies each. WebGPU only draws.
//
// Simulation and drawing are decoupled: the workers step as fast as they can
// (at most `Steps/frame` steps per displayed frame) and each frame draws the
// latest state, so a slow step never blocks panning or zooming.
//
// Positions are copied to every worker per step (structured clone) instead of
// shared: SharedArrayBuffer needs cross-origin isolation headers that a plain
// static server doesn't send. The copy is O(n) against O(n²) work.
import { Renderer } from '../renderer.js';
import { Camera2D } from '../camera2d.js';
import { PRESETS, generatePreset } from '../presets.js';

const $ = (id) => document.getElementById(id);

function fail(msg) {
  const el = $('error');
  el.textContent = msg;
  el.style.display = 'flex';
  $('panel').classList.add('hidden');
}

async function init() {
  if (!navigator.gpu) {
    fail('WebGPU is not available in this browser (it is used for drawing). Try a recent Chrome/Edge, or Firefox/Safari with WebGPU enabled.');
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    fail('No WebGPU adapter found.');
    return;
  }
  const device = await adapter.requestDevice();
  device.lost.then((info) => fail(`WebGPU device lost: ${info.message}`));
  device.addEventListener('uncapturederror', (e) => console.error(e.error.message));

  let wasmModule;
  try {
    wasmModule = await WebAssembly.compileStreaming(fetch(new URL('./nbody.wasm', import.meta.url)));
  } catch (e) {
    fail(`Could not load the WebAssembly kernel (needs SIMD support): ${e.message}`);
    return;
  }

  const canvas = $('canvas');
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  const renderer = await Renderer.create(device, context, format);
  const camera = new Camera2D();

  const cores = navigator.hardwareConcurrency || 4;
  $('gpu').textContent = `CPU: ${cores} logical cores · WebAssembly SIMD128`;

  // ---------- UI state ----------
  const ui = {
    preset: 'galaxy',
    count: 4096,
    threads: cores,
    dt: 0.001,
    substeps: 4,
    softening: 0.02,
    G: 1,
    brightness: 1,
    size: 1.5,
    trails: false,
    trailFade: 0.9,
    paused: false,
  };
  let massRef = 1;
  let speedScale = 1;

  const presetSel = $('preset');
  for (const [key, p] of Object.entries(PRESETS)) presetSel.add(new Option(p.name, key));
  for (let t = 1; t <= cores; t++) $('threads').add(new Option(String(t), String(t), false, t === ui.threads));

  const fmt = { dt: (v) => v.toFixed(4), softening: (v) => v.toFixed(3) };
  function bindSlider(id) {
    const input = $(id);
    const out = input.nextElementSibling;
    const show = () => (out.textContent = (fmt[id] ?? ((v) => String(v)))(ui[id]));
    input.value = ui[id];
    show();
    input.addEventListener('input', () => {
      ui[id] = parseFloat(input.value);
      show();
    });
    return () => {
      input.value = ui[id];
      show();
    };
  }
  const refresh = ['dt', 'substeps', 'softening', 'G', 'brightness', 'size', 'trailFade'].map(bindSlider);
  const refreshAll = () => refresh.forEach((f) => f());

  // ---------- Simulation state (CPU side) ----------
  let n = 0;
  let pos = new Float32Array(0);
  let vel = new Float32Array(0);
  let posBuffer, velBuffer;
  const view = { posBuffers: [], velBuffer: null, current: 0, count: 0 }; // what the Renderer reads
  let workers = [];
  let generation = 0; // bumped on reset/threads change; stale results are dropped
  let ready = false;
  let inFlight = false;
  let dirty = false;
  let simTime = 0;
  let stepsThisFrame = 0;
  let stepsSinceStats = 0;
  let stepMs = 0;

  // Resolves with the worker's next reply of the expected type. A reply to an
  // older request (e.g. a step still running when the slices change) is ignored.
  function request(worker, msg) {
    const expect = msg.type === 'init' ? 'ready' : 'done';
    return new Promise((resolve) => {
      worker.onmessage = (e) => e.data.type === expect && resolve(e.data);
      worker.postMessage(msg);
    });
  }

  function createWorkers(count) {
    workers.forEach((w) => w.terminate());
    workers = Array.from({ length: count }, () => {
      const w = new Worker(new URL('./worker.js', import.meta.url));
      w.onerror = (e) => fail(`CPU worker failed: ${e.message}`);
      return w;
    });
  }

  // Give every worker its slice (and the slice's velocities).
  async function partition() {
    const gen = ++generation;
    ready = false;
    inFlight = false;
    const active = workers.slice(0, Math.min(workers.length, n));
    const per = Math.ceil(n / active.length);
    view.slices = active.map((w, k) => ({ w, first: k * per, count: Math.max(0, Math.min(per, n - k * per)) }))
      .filter((s) => s.count > 0);
    await Promise.all(view.slices.map((s) =>
      request(s.w, { type: 'init', module: wasmModule, n, first: s.first, count: s.count, vel: vel.slice(4 * s.first, 4 * (s.first + s.count)) })));
    if (gen !== generation) return;
    ready = true;
    stepMs = 0;
  }

  async function reset({ fromPreset = true } = {}) {
    const p = PRESETS[ui.preset];
    if (fromPreset) {
      ui.dt = p.dt;
      ui.softening = p.softening;
      camera.set(p.view);
      refreshAll();
    }
    const data = generatePreset(ui.preset, ui.count, (Math.random() * 2 ** 31) | 0, { heavyOnly: false });
    n = ui.count;
    pos = data.pos;
    vel = data.vel;
    massRef = data.massRef;
    speedScale = p.speedScale;
    simTime = 0;

    posBuffer?.destroy();
    velBuffer?.destroy();
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    posBuffer = device.createBuffer({ size: 16 * n, usage });
    velBuffer = device.createBuffer({ size: 16 * n, usage });
    Object.assign(view, { posBuffers: [posBuffer], velBuffer, count: n });
    renderer.bindSimulation(view);
    dirty = true;
    await partition();
  }

  // One step: every worker computes its slice against all bodies.
  function runStep() {
    if (!ready || inFlight || ui.paused || stepsThisFrame >= ui.substeps) return;
    inFlight = true;
    const gen = generation;
    const t0 = performance.now();
    const msg = { type: 'step', pos, dt: ui.dt, G: ui.G, eps2: Math.max(ui.softening ** 2, 1e-12) };
    Promise.all(view.slices.map((s) => request(s.w, msg))).then((results) => {
      if (gen !== generation) return;
      for (const r of results) {
        pos.set(r.pos, 4 * r.first);
        vel.set(r.vel, 4 * r.first);
      }
      const ms = performance.now() - t0;
      stepMs = stepMs ? stepMs + 0.1 * (ms - stepMs) : ms;
      simTime += ui.dt;
      stepsThisFrame++;
      stepsSinceStats++;
      dirty = true;
      inFlight = false;
      runStep();
    });
  }

  function setPaused(v) {
    ui.paused = v;
    $('pause').textContent = v ? 'Resume' : 'Pause';
    if (!v) runStep();
  }
  function setTrails(v) {
    ui.trails = v;
    $('trails').checked = v;
  }

  presetSel.addEventListener('change', () => {
    ui.preset = presetSel.value;
    reset();
  });
  $('count').addEventListener('change', (e) => {
    ui.count = parseInt(e.target.value, 10);
    reset({ fromPreset: false });
  });
  $('threads').addEventListener('change', (e) => {
    ui.threads = parseInt(e.target.value, 10);
    createWorkers(ui.threads);
    partition(); // keeps the current state
  });
  $('reset').addEventListener('click', () => reset({ fromPreset: false }));
  $('pause').addEventListener('click', () => setPaused(!ui.paused));
  $('fit').addEventListener('click', () => camera.set(PRESETS[ui.preset].view));
  $('trails').addEventListener('change', (e) => setTrails(e.target.checked));

  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT' || e.ctrlKey || e.metaKey || e.altKey) return;
    switch (e.key.toLowerCase()) {
      case ' ': setPaused(!ui.paused); e.preventDefault(); break;
      case 'r': reset({ fromPreset: false }); break;
      case 't': setTrails(!ui.trails); break;
      case 'f': camera.set(PRESETS[ui.preset].view); break;
      case 'h': $('panel').classList.toggle('hidden'); break;
    }
  });

  // ---------- Pan / zoom ----------
  let drag = null;
  canvas.addEventListener('pointerdown', (e) => {
    drag = { x: e.clientX, y: e.clientY };
    canvas.setPointerCapture(e.pointerId);
    canvas.classList.add('dragging');
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return;
    camera.pan(e.clientX - drag.x, e.clientY - drag.y, canvas.clientWidth, canvas.clientHeight);
    drag = { x: e.clientX, y: e.clientY };
    renderer.clearNextFrame = true;
  });
  const endDrag = () => {
    drag = null;
    canvas.classList.remove('dragging');
  };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);
  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const r = canvas.getBoundingClientRect();
      const scale = e.deltaMode === 1 ? 33 : 1;
      camera.zoomAt(e.clientX - r.left, e.clientY - r.top, r.width, r.height, Math.exp(e.deltaY * scale * 0.0015));
      renderer.clearNextFrame = true;
    },
    { passive: false },
  );

  // ---------- Main loop ----------
  createWorkers(ui.threads);
  await reset();
  setTrails(ui.trails);

  const statsEl = $('stats');
  let frames = 0;
  let lastStats = performance.now();

  function frame(now) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    renderer.resize(w, h);
    camera.update(w / h);

    if (dirty) {
      device.queue.writeBuffer(posBuffer, 0, pos);
      device.queue.writeBuffer(velBuffer, 0, vel);
      dirty = false;
    }
    const encoder = device.createCommandEncoder();
    renderer.render(encoder, view, camera, {
      radius: 0.0025 * ui.size,
      minPixels: ui.size * dpr,
      brightness: 0.35 * ui.brightness * Math.sqrt(16384 / n),
      speedScale,
      massRef,
      trails: ui.trails,
      trailFade: ui.trailFade,
    });
    device.queue.submit([encoder.finish()]);

    stepsThisFrame = 0;
    runStep();

    frames++;
    const elapsed = now - lastStats;
    if (elapsed > 500) {
      const fps = (frames * 1000) / elapsed;
      const sps = (stepsSinceStats * 1000) / elapsed;
      const pairs = sps * n * n;
      statsEl.textContent =
        `FPS          ${fps.toFixed(1)}\n` +
        `Bodies       ${n.toLocaleString()}\n` +
        `Threads      ${view.slices?.length ?? 0}\n` +
        `Steps/s      ${sps.toFixed(0)}\n` +
        `Step time    ${stepMs.toFixed(2)} ms (wall clock)\n` +
        `Interactions ${pairs >= 1e9 ? (pairs / 1e9).toFixed(2) + ' G' : (pairs / 1e6).toFixed(1) + ' M'}/s\n` +
        `Sim time     ${simTime.toFixed(2)}`;
      frames = 0;
      stepsSinceStats = 0;
      lastStats = now;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

init().catch((e) => {
  console.error(e);
  fail(String(e));
});
