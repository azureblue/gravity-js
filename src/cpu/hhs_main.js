// Adaptive time steps on the CPU: the hierarchical integrator (hierarchical
// Hamiltonian splitting, src/integrator/hhs.hpp, built to src/cpu/hhs.wasm) in
// a Web Worker. The worker owns the bodies (double precision) and runs a batch
// of base steps per request; the page draws the float copies it returns.
// WebGPU only draws. One thread for now.
import { Renderer } from '../renderer.js';
import { Camera2D } from '../camera2d.js';
import { PRESETS, generatePreset } from '../presets.js';
import { Settings, pageSettings, scenarioSeed, selectValue, threadCount } from '../settings.js';
import { Toolset } from '../tools.js';
import { grownCapacity } from '../append.js';
import { requestAdapter, showAdapters } from '../gpu.js';
import { UNITS, formatDuration, formatLength, formatRate } from '../units.js';
import { radiusOf } from '../bodysoftening.js';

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
    wasmModule = await WebAssembly.compileStreaming(fetch(new URL('./hhs.wasm', import.meta.url)));
  } catch (e) {
    fail(`Could not load the WebAssembly integrator (needs SIMD support): ${e.message}`);
    return;
  }

  const canvas = $('canvas');
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  const renderer = await Renderer.create(device, context, format);
  const camera = new Camera2D();

  // Threads need one shared memory, so cross-origin isolation (serve.py sends the headers).
  let threadedModule = null;
  if (globalThis.crossOriginIsolated) {
    try {
      threadedModule = await WebAssembly.compileStreaming(fetch(new URL('./hhs_threads.wasm', import.meta.url)));
    } catch (e) {
      console.warn('Threads unavailable:', e);
    }
  }
  const cores = navigator.hardwareConcurrency || 4;
  const threadSel = $('threads');
  const maxThreads = threadedModule ? cores : 1;
  const startThreads = threadCount(Settings.cpuAdaptive.threads, maxThreads);
  for (let t = 1; t <= maxThreads; t++) threadSel.add(new Option(String(t), String(t), false, t === startThreads));
  threadSel.disabled = !threadedModule;
  $('gpu').textContent = `CPU: WebAssembly SIMD128 · double-precision state · ` +
    (threadedModule ? `up to ${cores} threads` : '1 thread (run serve.py for threads)');

  // ---------- UI state ----------
  const ui = pageSettings('cpuAdaptive');
  let massRef = 1;
  let speedScale = 1;

  const presetSel = $('preset');
  for (const [key, p] of Object.entries(PRESETS)) presetSel.add(new Option(p.name, key));
  presetSel.value = ui.preset;
  selectValue($('count'), ui.count);

  const fmt = { dt: (v) => formatDuration(v, units), softening: (v) => formatLength(v, units), bodySoftening: (v) => (v > 0 ? `×${v.toFixed(2)}` : 'off'), theta: (v) => v.toFixed(2), eta: (v) => v.toPrecision(2), energyAcc: (v) => v.toExponential(0), sizeScale: (v) => `×${v.toPrecision(3).replace(/\.0+$|(\.\d*?)0+$/, '$1')}` };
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
  const refresh = ['eta', 'energyAcc', 'dt', 'substeps', 'theta', 'softening', 'bodySoftening', 'G', 'brightness', 'size', 'sizeScale', 'trailFade'].map(bindSlider);
  const refreshAll = () => refresh.forEach((f) => f());

  // ---------- Worker ----------
  const worker = new Worker(new URL('./hhs_worker.js', import.meta.url));
  worker.onerror = (e) => fail(`Integrator worker failed: ${e.message}`);
  await new Promise((resolve) => {
    worker.onmessage = (e) => e.data.type === 'ready' && resolve();
    worker.postMessage({ type: 'init', module: wasmModule, threadedModule, threads: parseInt(threadSel.value, 10) });
  });

  // ---------- Simulation state (page side: what is drawn) ----------
  let n = 0;
  let capacity = 0; // the worker's
  let pos = new Float32Array(0);
  let vel = new Float32Array(0);
  let posBuffer, velBuffer;
  const view = { posBuffers: [], velBuffer: null, current: 0, count: 0 };
  let generation = 0; // bumped on reset: replies to older requests are dropped
  let requestId = 0;
  let lastThreads = 1;
  let inFlight = false;
  let dirty = false;
  let simTime = 0;
  let stepsThisFrame = 0;
  let stepsSinceStats = 0;
  let msPerStep = 0;
  let stepsPerRequest = 1;
  let last = { interactions: 0, deepest: 0, fastBodies: 0, arenaBytes: 0 };
  let E0 = null, E = null;
  let lastEnergyAt = 0;

  // Render buffers, grown with headroom.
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

  // Drawn arrays: the last reply, plus bodies added since (drawn at rest until
  // the next reply includes them).
  function appendDrawn(p, v) {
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
  }

  // New bodies go to the worker now: it applies them after a step in flight.
  function addBodies(p, v) {
    const total = n + p.length / 4;
    if (total > capacity) capacity = grownCapacity(total, capacity);
    worker.postMessage({ type: 'add', pos: p, vel: v, rad: radii(p, v), capacity });
    appendDrawn(p, v);
    E0 = null; // a new system: a new reference energy
  }

  function reset({ fromPreset = true } = {}) {
    const p = PRESETS[ui.preset];
    units = UNITS[p.units] ?? UNITS.solar; // first: the readouts below show values in them
    if (fromPreset) {
      ui.dt = p.dt;
      ui.softening = p.softening;
      ui.eta = p.eta;
      camera.set(p.view);
      refreshAll();
    }
    const data = generatePreset(ui.preset, ui.count, scenarioSeed(), { heavyOnly: false });
    pos = data.pos;
    vel = data.vel;
    n = pos.length / 4;
    massRef = data.massRef;
    speedScale = p.speedScale;
    simTime = 0;
    E0 = E = null;
    msPerStep = 0;
    stepsPerRequest = 1;

    generation++;
    inFlight = false;
    capacity = grownCapacity(n);
    worker.postMessage({ type: 'load', pos, vel, rad: radii(pos, vel), capacity });

    view.count = n;
    gpuCapacity = 0; // fresh buffers (and trails) for a new system
    ensureGpuBuffers();
    dirty = true;
    runStep();
  }

  // Radii of planets, stars and black holes (0 for the rest), for the per-body softening.
  function radii(p, v) {
    const r = new Float64Array(p.length / 4);
    for (let i = 0; i < r.length; i++) r[i] = radiusOf(p, v, i, units);
    return r;
  }

  function params() {
    return {
      G: ui.G,
      eps2: Math.max(ui.softening ** 2, 1e-12),
      bodySoft: ui.bodySoftening,
      eta: ui.eta,
      theta: ui.theta,
      maxDepth: ui.maxDepth,
      treeMin: ui.treeMin,
      groupSize: ui.groupSize,
      leafSize: ui.leafSize,
      energyAcc: ui.energyAcc,
    };
  }

  // One request: a batch of base steps sized to the frame budget.
  function runStep() {
    if (inFlight || ui.paused || stepsThisFrame >= ui.substeps) return;
    inFlight = true;
    const gen = generation;
    const steps = Math.max(1, Math.min(ui.substeps - stepsThisFrame, stepsPerRequest));
    const now = performance.now();
    const wantEnergy = n <= ui.energyMaxBodies && now - lastEnergyAt > 500;
    if (wantEnergy) lastEnergyAt = now;
    const id = ++requestId; // a reply to a request from before a reset is dropped
    worker.onmessage = (e) => {
      const r = e.data;
      if (r.type === 'error') return fail(`Integrator worker failed: ${r.message}`);
      if (r.type !== 'done' || r.id !== id || gen !== generation) return;
      lastThreads = r.threads;
      onStepped(r);
    };
    worker.postMessage({ type: 'step', id, adaptive: ui.integrator === 'adaptive', dt: ui.dt, steps, params: params(), energy: wantEnergy });
  }

  function onStepped(r) {
    const ema = (old, v) => (old ? old + 0.2 * (v - old) : v);
    msPerStep = ema(msPerStep, r.ms / r.steps);
    stepsPerRequest = Math.max(1, Math.floor(ui.frameBudget / Math.max(msPerStep, 0.01)));
    last = {
      interactions: r.stats.interactions / r.steps,
      deepest: r.stats.deepest,
      fastBodies: r.stats.fastBodies / r.steps,
      arenaBytes: r.stats.arenaBytes,
    };
    if (r.energy !== null) {
      E = r.energy;
      if (E0 === null) E0 = E;
    } else if (r.n > ui.energyMaxBodies) {
      E0 = E = null;
    }
    // Bodies added while this step ran are not in its reply yet: keep drawing them.
    const extraPos = pos.subarray(4 * r.n), extraVel = vel.subarray(4 * r.n);
    if (extraPos.length) {
      pos = new Float32Array(pos.length);
      pos.set(r.pos);
      pos.set(extraPos, r.pos.length);
      vel = new Float32Array(vel.length);
      vel.set(r.vel);
      vel.set(extraVel, r.vel.length);
    } else {
      pos = r.pos;
      vel = r.vel;
    }
    simTime += ui.dt * r.steps;
    stepsThisFrame += r.steps;
    stepsSinceStats += r.steps;
    dirty = true;
    inFlight = false;
    runStep();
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
  threadSel.addEventListener('change', () => {
    worker.postMessage({ type: 'threads', threads: parseInt(threadSel.value, 10) });
    msPerStep = 0;
    stepsPerRequest = 1;
  });
  $('integrator').value = ui.integrator;
  $('eta').disabled = $('energyAcc').disabled = ui.integrator !== 'adaptive';
  $('integrator').addEventListener('change', (e) => {
    ui.integrator = e.target.value;
    $('eta').disabled = $('energyAcc').disabled = ui.integrator !== 'adaptive';
    msPerStep = 0;
    stepsPerRequest = 1;
  });
  // Energy is only comparable within the same G and softening.
  for (const id of ['G', 'softening']) $(id).addEventListener('input', () => (E0 = null));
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
      case 'h': $('panel').classList.toggle('hidden'); tools.toggleHidden(); break;
    }
  });

  // ---------- Tools: pan/zoom and adding bodies ----------
  const tools = new Toolset({
    canvas,
    camera,
    onAdd: (p, v) => addBodies(p, v),
    onViewChange: () => (renderer.clearNextFrame = true),
    softening: () => ui.softening,
    units: () => units,
  });

  // ---------- Main loop ----------
  reset();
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
      debrisSize: 0, // no merging here: debris is a plain speck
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
      const adaptive = ui.integrator === 'adaptive';
      const drift = E0 !== null && E !== null && E0 !== 0 ? Math.abs((E - E0) / E0).toExponential(1) : n > ui.energyMaxBodies ? `(n > ${ui.energyMaxBodies})` : '…';
      statsEl.textContent =
        (ui.paused ? `FPS          ${fps.toFixed(1)} (paused)\n` : `FPS          ${ups.toFixed(1)}  (screen ${fps.toFixed(0)})\n`) +
        `Bodies       ${n.toLocaleString()}\n` +
        `Threads      ${lastThreads}\n` +
        `Steps/s      ${sps.toFixed(0)} (base steps)\n` +
        `Step time    ${msPerStep.toFixed(2)} ms\n` +
        `Per body     ${(last.interactions / Math.max(n, 1)).toFixed(0)} interactions/step\n` +
        (adaptive ? `Fast bodies  ${last.fastBodies.toFixed(0)}/step, ${last.deepest} levels deep\n` : '') +
        `Energy drift ${drift}\n` +
        `Sim time     ${formatTime(simTime)}\n` +
        `Sim speed    ${simSpeed(simTime, elapsed)}`;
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
