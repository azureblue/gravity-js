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
import { Settings, pageSettings, scenarioSeed, selectValue, threadCount } from '../settings.js';
import { Toolset } from '../tools.js';
import { grownCapacity } from '../append.js';
import { requestAdapter, showAdapters } from '../gpu.js';
import { UNITS, formatDuration, formatLength, formatRate } from '../units.js';
import { CpuStepControl, bindAdaptive, bindCheckbox, formatStep } from '../stepcontrol.js';
import { correctCpu } from '../bodysoftening.js';
import { wantsCompaction, filterAlive } from '../compact.js';

const $ = (id) => document.getElementById(id);

// The scenario's units (src/units.js): times, speeds and lengths are shown in them.
let units = UNITS.solar;
function formatTime(t) {
  return formatDuration(t, units);
}

// Simulated time per second of real time.
let lastSimTime = null;
function simSpeed(t, ms) {
  const rate = lastSimTime === null || t < lastSimTime ? null : ((t - lastSimTime) * 1000) / ms;
  lastSimTime = t;
  return rate === null ? '…' : formatRate(rate, units);
}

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
  const adapter = await requestAdapter();
  if (!adapter) {
    fail('No WebGPU adapter found.');
    return;
  }
  showAdapters(adapter); // fills the GPU select (async; the page goes on)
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
  const ui = pageSettings('cpuAllPairs');
  ui.threads = threadCount(ui.threads, cores);
  let massRef = 1;
  let speedScale = 1;

  const presetSel = $('preset');
  for (const [key, p] of Object.entries(PRESETS)) presetSel.add(new Option(p.name, key));
  presetSel.value = ui.preset;
  selectValue($('count'), ui.count);
  for (let t = 1; t <= cores; t++) $('threads').add(new Option(String(t), String(t), false, t === ui.threads));

  const fmt = { dt: (v) => formatDuration(v, units), softening: (v) => formatLength(v, units), bodySoftening: (v) => (v > 0 ? `×${v.toFixed(2)}` : 'off'), debrisSize: (v) => `×${v >= 10 ? v.toFixed(0) : v.toPrecision(2)}`, sizeScale: (v) => `×${v.toPrecision(3).replace(/\.0+$|(\.\d*?)0+$/, '$1')}` };
  // Sliders with data-log move the exponent: the value is 10^slider.
  function bindSlider(id) {
    const input = $(id);
    const out = input.nextElementSibling;
    const log = input.dataset.log !== undefined;
    const show = () => (out.textContent = (fmt[id] ?? ((v) => String(v)))(ui[id]));
    const sync = () => {
      input.value = log ? Math.log10(ui[id]) : ui[id];
      show();
    };
    sync();
    input.addEventListener('input', () => {
      ui[id] = log ? 10 ** parseFloat(input.value) : parseFloat(input.value);
      show();
    });
    return sync;
  }
  const refresh = ['dt', 'substeps', 'softening', 'bodySoftening', 'debrisSize', 'G', 'brightness', 'size', 'sizeScale', 'trailFade'].map(bindSlider);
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
  const control = new CpuStepControl(); // the step (adaptive or fixed) and the sim time
  let mergedCount = 0; // bodies merged away (on contact) since the reset
  let deadCount = 0; // of those, still in the arrays (massless): removed once enough gather (compact.js)
  let contactStep = 0; // debris contacts are checked every 4th step (bodysoftening.js, correctCpu)
  let stepsThisFrame = 0;
  let stepsSinceStats = 0;
  let stepMs = 0;
  let lastThreads = 0;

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

  // Workers get memory for `capacity` bodies; they are re-initialized only when
  // n outgrows it. Slices are computed per step from the current n.
  let capacity = 0;
  async function initWorkers() {
    const gen = ++generation;
    ready = false;
    inFlight = false;
    capacity = grownCapacity(n, capacity);
    await Promise.all(workers.map((w) => request(w, { type: 'init', module: wasmModule, capacity })));
    if (gen !== generation) return;
    ready = true;
    stepMs = 0;
    runStep();
  }

  function slices() {
    const active = Math.min(workers.length, n);
    const per = Math.ceil(n / active);
    const out = [];
    for (let k = 0; k < active; k++) {
      const first = k * per, count = Math.min(per, n - first);
      if (count > 0) out.push({ w: workers[k], first, count });
    }
    return out;
  }

  // Render buffers, grown with headroom like the simulation.
  let gpuCapacity = 0;
  function ensureGpuBuffers() {
    if (n <= gpuCapacity && posBuffer) return;
    gpuCapacity = grownCapacity(n, gpuCapacity);
    posBuffer?.destroy();
    velBuffer?.destroy();
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    posBuffer = device.createBuffer({ size: 16 * gpuCapacity, usage });
    velBuffer = device.createBuffer({ size: 16 * gpuCapacity, usage });
    Object.assign(view, { posBuffers: [posBuffer], velBuffer });
    renderer.bindSimulation(view);
  }

  // New bodies go at the end: a step in flight only touches the old indices.
  function addBodies(p, v) {
    const np = new Float32Array(pos.length + p.length);
    np.set(pos);
    np.set(p, pos.length);
    const nv = new Float32Array(vel.length + v.length);
    nv.set(vel);
    nv.set(v, vel.length);
    pos = np;
    vel = nv;
    n = pos.length / 4;
    control.add(p);
    view.count = n;
    ensureGpuBuffers();
    dirty = true;
    if (n > capacity) initWorkers();
  }

  async function reset({ fromPreset = true } = {}) {
    const p = PRESETS[ui.preset];
    units = UNITS[p.units] ?? UNITS.solar; // first: the readouts below show values in them
    if (fromPreset) {
      ui.dt = p.dt;
      ui.softening = p.softening;
      camera.set(p.view);
      refreshAll();
    }
    const data = generatePreset(ui.preset, ui.count, scenarioSeed(), { heavyOnly: false });
    n = data.pos.length / 4; // not always ui.count (the empty scenario)
    pos = data.pos;
    vel = data.vel;
    massRef = data.massRef;
    speedScale = p.speedScale;
    control.reset(pos, ui.dt);
    mergedCount = 0;
    deadCount = 0;

    view.count = n;
    gpuCapacity = 0; // fresh buffers (and trails) for a new system
    ensureGpuBuffers();
    dirty = true;
    capacity = 0;
    await initWorkers();
  }

  // Removes the bodies merged away once enough have gathered (they still cost their share of every step).
  function dropMerged() {
    const all = pos.length / 4;
    if (!wantsCompaction(deadCount, all)) return;
    const kept = filterAlive(pos, vel, all);
    pos = kept.pos;
    vel = kept.vel;
    n = kept.alive;
    deadCount = 0;
    view.count = n;
    control.rebase(pos);
  }

  // One step: every worker computes its slice against all bodies.
  function runStep() {
    if (!ready || inFlight || ui.paused || stepsThisFrame >= ui.substeps) return;
    inFlight = true;
    const gen = generation;
    const t0 = performance.now();
    control.configure({ ...ui, units });
    const { dt, kick } = control.next(pos, vel, n);
    // The kernel kicks by G dt: a kick of `kick` with a drift of `dt` is G kick / dt.
    const base = { type: 'step', pos, n, dt, G: (ui.G * kick) / dt, eps2: Math.max(ui.softening ** 2, 1e-12) };
    const work = slices();
    Promise.all(work.map((s) =>
      request(s.w, { ...base, first: s.first, count: s.count, vel: vel.slice(4 * s.first, 4 * (s.first + s.count)) })))
      .then((results) => {
        if (gen !== generation) return;
        for (const r of results) {
          pos.set(r.pos, 4 * r.first); // `pos` may have grown meanwhile: same indices
          vel.set(r.vel, 4 * r.first);
        }
        const merged = correctCpu(pos, vel, base.n, { ...ui, units, dt, kick, debris: (contactStep++ & 3) === 0 }); // pairs of real bodies: their radii
        mergedCount += merged;
        deadCount += merged;
        dropMerged();
        const ms = performance.now() - t0;
        stepMs = stepMs ? stepMs + 0.1 * (ms - stepMs) : ms;
        lastThreads = work.length;
        control.done();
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
    capacity = 0;
    initWorkers(); // keeps the current state
  });
  $('reset').addEventListener('click', () => reset({ fromPreset: false }));
  $('pause').addEventListener('click', () => setPaused(!ui.paused));
  $('fit').addEventListener('click', () => camera.set(PRESETS[ui.preset].view));
  $('trails').addEventListener('change', (e) => setTrails(e.target.checked));
  bindAdaptive(ui, $('adaptive'));
  bindCheckbox(ui, 'collisions', $('collisions'));

  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT' || e.ctrlKey || e.metaKey || e.altKey) return;
    switch (e.key.toLowerCase()) {
      case ' ': setPaused(!ui.paused); e.preventDefault(); break;
      case 'r': reset({ fromPreset: false }); break;
      case 't': setTrails(!ui.trails); break;
      case 'f': camera.set(PRESETS[ui.preset].view); break;
      case 'h': $('panel').classList.toggle('hidden'); tools.toggleHidden(); break;
    }
  });

  // ---------- Tools: pan/zoom and adding bodies ----------
  const tools = new Toolset({
    canvas,
    camera,
    onAdd: (pos, vel) => addBodies(pos, vel),
    onViewChange: () => (renderer.clearNextFrame = true),
    softening: () => ui.softening,
    units: () => units,
  });

  // ---------- Main loop ----------
  createWorkers(ui.threads);
  await reset();
  setTrails(ui.trails);
  setPaused(ui.paused);
  if (!ui.panels) {
    $('panel').classList.add('hidden');
    tools.toggleHidden();
  }

  const statsEl = $('stats');
  let frames = 0;
  // The screen redraws every frame whatever the workers do: FPS counts the
  // frames that showed a new simulation state.
  let updates = 0;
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
      updates++;
      device.queue.writeBuffer(posBuffer, 0, pos);
      device.queue.writeBuffer(velBuffer, 0, vel);
      dirty = false;
    }
    const encoder = device.createCommandEncoder();
    renderer.render(encoder, view, camera, {
      radius: ui.pointRadius * ui.size,
      minPixels: ui.size * dpr,
      brightness: ui.exposure * ui.brightness * Math.sqrt(ui.exposureBodies / Math.max(n, 1024)),
      speedScale,
      massRef,
      sizeScale: ui.sizeScale,
      debrisSize: ui.collisions ? ui.debrisSize : 0, // drawn at its collision size only when it collides
      units,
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
      const ups = (updates * 1000) / elapsed;
      const sps = (stepsSinceStats * 1000) / elapsed;
      const pairs = sps * n * n;
      statsEl.textContent =
        (ui.paused ? `FPS          ${fps.toFixed(1)} (paused)\n` : `FPS          ${ups.toFixed(1)}  (screen ${fps.toFixed(0)})\n`) +
        `Bodies       ${(n - deadCount).toLocaleString()}${mergedCount ? ` (${mergedCount.toLocaleString()} merged)` : ''}\n` +
        `Threads      ${lastThreads}\n` +
        `Steps/s      ${sps.toFixed(0)}\n` +
        `Step time    ${stepMs.toFixed(2)} ms (wall clock)\n` +
        `Interactions ${pairs >= 1e9 ? (pairs / 1e9).toFixed(2) + ' G' : (pairs / 1e6).toFixed(1) + ' M'}/s\n` +
        `Step         ${formatStep(control.dt, ui.dt, units, ui.adaptive)}\n` +
                `Sim time     ${formatTime(control.time)}\n` +
        `Sim speed    ${simSpeed(control.time, elapsed)}`;
      frames = 0;
      updates = 0;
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
