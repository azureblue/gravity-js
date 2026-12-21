// Barnes–Hut on the CPU: a WebAssembly SIMD kernel (src/cpu/bh.cpp) in Web
// Workers. Every worker builds the whole tree from all positions (no shared
// memory) and computes accelerations for its range of the Morton-sorted bodies,
// in groups of nearby bodies that share one tree walk. The main thread
// integrates. WebGPU only draws.
//
// Stepping and drawing are decoupled as on the CPU all-pairs page. Leaf and
// group sizes are autotuned from the workers' timings.
import { Renderer } from '../renderer.js';
import { Camera2D } from '../camera2d.js';
import { PRESETS, generatePreset } from '../presets.js';
import { Settings, pageSettings, scenarioSeed, selectValue, threadCount } from '../settings.js';
import { Toolset } from '../tools.js';
import { grownCapacity } from '../append.js';
import { SharedEngine } from './bh_shared.js';
import { Autotuner } from '../autotune.js';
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
    wasmModule = await WebAssembly.compileStreaming(fetch(new URL('./bh.wasm', import.meta.url)));
  } catch (e) {
    fail(`Could not load the WebAssembly kernel (needs SIMD support): ${e.message}`);
    return;
  }

  // With cross-origin isolation (serve.py) all workers share one memory: the tree
  // is built once and nothing is copied. Otherwise positions are copied per step.
  let shared = null;
  if (SharedEngine.supported()) {
    try {
      shared = new SharedEngine(await WebAssembly.compileStreaming(fetch(new URL('./bh_shared.wasm', import.meta.url))));
    } catch (e) {
      console.warn('Shared-memory mode unavailable, copying instead:', e);
    }
  }

  const canvas = $('canvas');
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  const renderer = await Renderer.create(device, context, format);
  const camera = new Camera2D();

  const cores = navigator.hardwareConcurrency || 4;
  $('gpu').textContent = `CPU: ${cores} logical cores · WebAssembly SIMD128 · ` +
    (shared ? 'shared memory' : 'copy mode (run serve.py for shared memory)');

  // ---------- UI state ----------
  const ui = pageSettings('cpuBarnesHut');
  ui.threads = threadCount(ui.threads, cores);
  let massRef = 1;
  let speedScale = 1;

  const presetSel = $('preset');
  for (const [key, p] of Object.entries(PRESETS)) presetSel.add(new Option(p.name, key));
  presetSel.value = ui.preset;
  selectValue($('count'), ui.count);
  for (let t = 1; t <= cores; t++) $('threads').add(new Option(String(t), String(t), false, t === ui.threads));

  const fmt = { dt: (v) => formatDuration(v, units), softening: (v) => formatLength(v, units), bodySoftening: (v) => (v > 0 ? `×${v.toFixed(2)}` : 'off'), debrisSize: (v) => `×${v >= 10 ? v.toFixed(0) : v.toPrecision(2)}`, theta: (v) => v.toFixed(2) , sizeScale: (v) => `×${v.toPrecision(3).replace(/\.0+$|(\.\d*?)0+$/, '$1')}` };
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
  const refresh = ['dt', 'substeps', 'theta', 'softening', 'bodySoftening', 'debrisSize', 'G', 'brightness', 'size', 'sizeScale', 'trailFade'].map(bindSlider);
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
  let buildMs = 0;
  let forceMs = 0;
  let interactionsPerBody = 0;
  let lastThreads = 0;

  // Leaf size (bodies per tree leaf) x group size (bodies sharing one walk):
  // the fastest depends on the CPU (caches), so it is measured.
  const variants = [[4, 8], [8, 16], [8, 32], [16, 32], [16, 64]].map(([leaf, group]) => ({ label: `leaf ${leaf}, group ${group}`, leaf, group }));
  const tuner = new Autotuner(variants, { fallback: 1, warmup: 1, samples: 3 });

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
      const w = new Worker(new URL('./bh_worker.js', import.meta.url));
      w.onerror = (e) => fail(`CPU worker failed: ${e.message}`);
      return w;
    });
  }

  // Workers get memory for `capacity` bodies; they are re-initialized only when
  // n outgrows it. Slices (ranges of the sorted bodies) are computed per step.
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
    tuner.reset();
    runStep();
  }

  function slices() {
    const active = Math.max(1, Math.min(workers.length, Math.floor(n / 64)));
    const per = Math.ceil(n / active / 64) * 64; // whole groups per worker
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

  // Shared mode: additions wait until no step is running (the memory may grow).
  let pending = [];
  async function applyPending() {
    const batch = pending;
    pending = [];
    for (const [p, v] of batch) await shared.add(p, v);
    n = shared.n;
    view.count = n;
    ensureGpuBuffers();
    dirty = true;
  }

  // New bodies go at the end: a step in flight only returns old indices.
  function addBodies(p, v) {
    control.add(p);
    if (shared) {
      pending.push([p, v]);
      if (!inFlight) applyPending().then(runStep);
      return;
    }
    const np = new Float32Array(pos.length + p.length);
    np.set(pos);
    np.set(p, pos.length);
    const nv = new Float32Array(vel.length + v.length);
    nv.set(vel);
    nv.set(v, vel.length);
    pos = np;
    vel = nv;
    n = pos.length / 4;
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
    if (shared) {
      const gen = ++generation;
      ready = false;
      inFlight = false;
      pending = [];
      await shared.load(pos, vel, ui.threads);
      if (gen !== generation) return;
      ready = true;
      tuner.reset();
      runStep();
      return;
    }
    capacity = 0;
    await initWorkers();
  }

  // One step: every worker builds the tree and computes its range; then kick + drift here.
  function runStep() {
    if (!ready || inFlight || ui.paused || stepsThisFrame >= ui.substeps) return;
    inFlight = true;
    const gen = generation;
    const t0 = performance.now();
    const { config, tag } = tuner.next();
    control.configure({ ...ui, units });
    if (shared) {
      const stepN = n;
      const { dt, kick } = control.next(shared.posView(), shared.velView(), stepN);
      shared.step({ theta: ui.theta, eps2: Math.max(ui.softening ** 2, 1e-12), leaf: config.leaf, group: config.group, kick: ui.G * kick, dt })
        .then(async (r) => {
          if (gen !== generation) return;
          const merged = correctCpu(shared.posView(), shared.velView(), stepN, { ...ui, units, dt, kick, debris: (contactStep++ & 3) === 0 }); // pairs of real bodies
          mergedCount += merged;
          deadCount += merged;
          tuner.record(tag, r.buildMs + r.forceMs);
          finishStep(t0, r.buildMs, r.forceMs, r.interactions / stepN, r.threads);
          if (pending.length) await applyPending();
          if (wantsCompaction(deadCount, shared.n)) {
            // drop the merged-away bodies (shared memory: reload it)
            const kept = filterAlive(shared.posView(), shared.velView(), shared.n);
            await shared.load(kept.pos, kept.vel, ui.threads);
            if (gen !== generation) return;
            n = shared.n;
            view.count = n;
            deadCount = 0;
            control.rebase(kept.pos);
          }
          inFlight = false;
          runStep();
        });
      return;
    }
    const { dt, kick: kickDt } = control.next(pos, vel, n);
    const base = { type: 'step', pos, n, theta: ui.theta, eps2: Math.max(ui.softening ** 2, 1e-12), leaf: config.leaf, group: config.group };
    const work = slices();
    const stepN = n;
    Promise.all(work.map((s) => request(s.w, { ...base, first: s.first, count: s.count }))).then((results) => {
      if (gen !== generation) return;
      const kick = ui.G * kickDt;
      let inter = 0, b = 0, f = 0;
      for (const r of results) {
        const { idx, acc } = r;
        for (let k = 0; k < idx.length; k++) {
          const i = 4 * idx[k];
          for (let c = 0; c < 3; c++) {
            vel[i + c] += acc[4 * k + c] * kick;
            pos[i + c] += vel[i + c] * dt;
          }
        }
        inter += r.interactions;
        b = Math.max(b, r.buildMs);
        f = Math.max(f, r.forceMs);
      }
      const merged = correctCpu(pos, vel, stepN, { ...ui, units, dt, kick: kickDt, debris: (contactStep++ & 3) === 0 }); // pairs of real bodies: their radii
      mergedCount += merged;
      deadCount += merged;
      if (wantsCompaction(deadCount, pos.length / 4)) {
        // drop the merged-away bodies (the workers get the state with every step)
        const kept = filterAlive(pos, vel, pos.length / 4);
        pos = kept.pos;
        vel = kept.vel;
        n = kept.alive;
        view.count = n;
        deadCount = 0;
        control.rebase(pos);
      }
      tuner.record(tag, b + f);
      finishStep(t0, b, f, inter / stepN, work.length);
      inFlight = false;
      runStep();
    });
  }

  function finishStep(t0, b, f, perBody, threads) {
    const ema = (old, v) => (old ? old + 0.1 * (v - old) : v);
    stepMs = ema(stepMs, performance.now() - t0);
    buildMs = ema(buildMs, b);
    forceMs = ema(forceMs, f);
    interactionsPerBody = perBody;
    lastThreads = threads;
    control.done();
    stepsThisFrame++;
    stepsSinceStats++;
    dirty = true;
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
  $('threads').addEventListener('change', async (e) => {
    ui.threads = parseInt(e.target.value, 10);
    if (shared) {
      const gen = ++generation; // drop a step in flight (its workers are replaced)
      ready = false;
      inFlight = false;
      await shared.setThreads(ui.threads);
      if (gen !== generation) return;
      ready = true;
      tuner.reset();
      runStep();
      return;
    }
    createWorkers(ui.threads);
    capacity = 0;
    initWorkers(); // keeps the current state
  });
  $('theta').addEventListener('change', () => tuner.reset()); // changes the work per variant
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
  if (!shared) createWorkers(ui.threads);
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
      // Shared mode: straight from the workers' memory (a step may be writing it:
      // at worst a body is drawn half-updated for one frame).
      device.queue.writeBuffer(posBuffer, 0, shared ? shared.posView() : pos);
      device.queue.writeBuffer(velBuffer, 0, shared ? shared.velView() : vel);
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
      statsEl.textContent =
        (ui.paused ? `FPS          ${fps.toFixed(1)} (paused)\n` : `FPS          ${ups.toFixed(1)}  (screen ${fps.toFixed(0)})\n`) +
        `Bodies       ${(n - deadCount).toLocaleString()}${mergedCount ? ` (${mergedCount.toLocaleString()} merged)` : ''}\n` +
        `Threads      ${lastThreads}${shared ? ' (shared memory)' : ' (copying)'}\n` +
        `Steps/s      ${sps.toFixed(0)}\n` +
        `Step time    ${stepMs.toFixed(2)} ms (wall clock)\n` +
        `  tree       ${buildMs.toFixed(2)} ms (slowest worker)\n` +
        `  forces     ${forceMs.toFixed(2)} ms (slowest worker)\n` +
        `Per body     ${interactionsPerBody.toFixed(0)} interactions\n` +
        `Variant      ${tuner.status}\n` +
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
