// Adaptive time steps on the GPU: the hierarchical integrator of src/hhs
// (simulation.js) with the shared renderer, presets and tools.
import { AdaptiveSimulation } from './simulation.js';
import { Renderer } from '../renderer.js';
import { Camera2D } from '../camera2d.js';
import { GpuTimer } from '../timer.js';
import { PRESETS, generatePreset } from '../presets.js';
import { pageSettings, scenarioSeed, selectValue } from '../settings.js';
import { Toolset } from '../tools.js';
import { requestAdapter, showAdapters } from '../gpu.js';
import { UNITS, formatDuration, formatLength, formatRate } from '../units.js';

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

// Timer pairs: 0 = the step pass (all base steps of a frame), 1 = render.
const TIMER_STEP = 0, TIMER_RENDER = 1;
// The single-workgroup kernel takes over at the first level of at most this many bodies.
const DEEP_SET = 256;
const MAX_LEVELS = 4;

// radii, k: the per-body softening (pairs of bodies with radii: k x the larger one, at least eps).
function energy(s, G, eps2, radii, k) {
  let K = 0, U = 0;
  for (let i = 0; i < s.n; i++) K += 0.5 * s.m[i] * (s.vx[i] ** 2 + s.vy[i] ** 2 + s.vz[i] ** 2);
  for (let i = 0; i < s.n; i++) {
    const xi = s.x[i], yi = s.y[i], zi = s.z[i], mi = s.m[i], ri = radii?.[i] ?? 0;
    for (let j = i + 1; j < s.n; j++) {
      let e2 = eps2;
      const rj = radii?.[j] ?? 0;
      if (ri > 0 && rj > 0) e2 = Math.max(eps2, (k * Math.max(ri, rj)) ** 2);
      U -= (G * mi * s.m[j]) / Math.sqrt((xi - s.x[j]) ** 2 + (yi - s.y[j]) ** 2 + (zi - s.z[j]) ** 2 + e2);
    }
  }
  return K + U;
}

async function init() {
  if (!navigator.gpu) {
    fail('WebGPU is not available in this browser. Try a recent Chrome/Edge, or Firefox/Safari with WebGPU enabled.');
    return;
  }
  const adapter = await requestAdapter();
  if (!adapter) {
    fail('No WebGPU adapter found.');
    return;
  }
  showAdapters(adapter); // fills the GPU select (async; the page goes on)
  const device = await adapter.requestDevice({
    requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [],
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  device.lost.then((info) => fail(`WebGPU device lost: ${info.message}`));
  device.addEventListener('uncapturederror', (e) => console.error(e.error.message));

  const canvas = $('canvas');
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  const sim = await AdaptiveSimulation.create(device);
  const renderer = await Renderer.create(device, context, format);
  const camera = new Camera2D();
  const timer = new GpuTimer(device, 2);

  const info = adapter.info ?? {};
  const gpuName = [info.vendor, info.architecture, info.description].filter(Boolean).join(' · ') || 'unknown GPU';
  const software = adapter.isFallbackAdapter || info.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(gpuName);
  $('gpu').textContent = (software ? '⚠ Software rendering: ' : 'GPU: ') + gpuName + ' · fixed-point state';
  $('gpu').classList.toggle('warn', software);

  // ---------- UI state ----------
  const ui = pageSettings('gpuAdaptive');
  let massRef = 1;
  let speedScale = 1;
  sim.treeMin = ui.treeMin;

  const presetSel = $('preset');
  for (const [key, p] of Object.entries(PRESETS)) presetSel.add(new Option(p.name, key));
  presetSel.value = ui.preset;
  selectValue($('count'), ui.count);

  const fmt = {
    dt: (v) => formatDuration(v, units), softening: (v) => formatLength(v, units), bodySoftening: (v) => (v > 0 ? `×${v.toFixed(2)}` : 'off'), theta: (v) => v.toFixed(2), eta: (v) => v.toPrecision(2),
    energyAcc: (v) => v.toExponential(0), budget: (v) => `${v} ms`,
    sizeScale: (v) => `×${v.toPrecision(3).replace(/\.0+$|(\.\d*?)0+$/, '$1')}`,
  };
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
  const refresh = ['eta', 'energyAcc', 'dt', 'substeps', 'budget', 'theta', 'softening', 'bodySoftening', 'G', 'brightness', 'size', 'sizeScale', 'trailFade'].map(bindSlider);
  const refreshAll = () => refresh.forEach((f) => f());

  // ---------- Statistics, energy and the number of dispatched levels ----------
  let levelStats = null; // the latest readStats()
  let E0 = null, E = null;
  let busy = false;
  let generation = 0; // bumped on reset: late results of the old system are dropped
  function chooseLevels(st) {
    if (ui.levels > 0) return ui.levels;
    for (let d = 1; d <= MAX_LEVELS; d++) if (d > st.deepest || st.maxSet[d] <= DEEP_SET) return d;
    return MAX_LEVELS;
  }
  async function poll() {
    if (busy) return;
    busy = true;
    const gen = generation;
    try {
      const st = await sim.readStats();
      if (gen !== generation) return;
      levelStats = st;
      if (st.levelSteps[0] > 0) sim.levels = chooseLevels(st);
      if (sim.count <= ui.energyMaxBodies && sim.count > 0) {
        const s = await sim.readState();
        if (gen !== generation || s.n !== sim.count) return;
        E = energy(s, ui.G, Math.max(ui.softening ** 2, 1e-12), sim.radii, ui.bodySoftening);
        E0 ??= E;
      } else {
        E0 = E = null;
      }
    } finally {
      busy = false;
    }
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
    sim.levels = ui.levels > 0 ? ui.levels : 2;
    sim.load(data.pos, data.vel, { softening: ui.softening, units });
    renderer.bindSimulation(sim);
    massRef = data.massRef;
    speedScale = p.speedScale;
    timer.ms.fill(0);
    timer.resetStepCost();
    generation++;
    levelStats = null;
    E0 = E = null;
  }

  function setPaused(v) {
    ui.paused = v;
    $('pause').textContent = v ? 'Resume' : 'Pause';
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
  $('integrator').value = ui.integrator;
  const adaptiveOnly = () => ($('eta').disabled = $('energyAcc').disabled = ui.integrator !== 'adaptive');
  adaptiveOnly();
  $('integrator').addEventListener('change', (e) => {
    ui.integrator = e.target.value;
    adaptiveOnly();
    timer.resetStepCost();
  });
  $('auto').checked = ui.autoSteps;
  $('auto').addEventListener('change', (e) => (ui.autoSteps = e.target.checked));
  if (!timer.enabled) {
    ui.autoSteps = false;
    $('auto').checked = false;
    $('auto').disabled = true;
  }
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
  let boundVersion = -1; // rebind the renderer when the simulation reallocates
  const tools = new Toolset({
    canvas,
    camera,
    onAdd: (pos, vel) => {
      sim.append(pos, vel, ui.softening);
      E0 = null; // a new system: a new reference energy
    },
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

  function stepsThisFrame() {
    if (!ui.autoSteps || !timer.stepMs) return ui.substeps;
    return Math.max(1, Math.min(ui.substeps, Math.floor(ui.budget / timer.stepMs)));
  }

  const statsEl = $('stats');
  let frames = 0, stepsSinceStats = 0;
  let lastStats = performance.now(), lastFrame = lastStats;
  let worstFrame = 0, bestFrame = Infinity, intervals = [];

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
    if (sim.version !== boundVersion) {
      renderer.bindSimulation(sim);
      boundVersion = sim.version;
    }

    const encoder = device.createCommandEncoder();
    const steps = ui.paused || sim.count === 0 ? 0 : stepsThisFrame();
    if (steps > 0) {
      sim.step(encoder, {
        dt: ui.dt, G: ui.G, softening: ui.softening, bodySoftening: ui.bodySoftening, eta: ui.eta, theta: ui.theta, leafSize: ui.leafSize,
        energyAcc: ui.energyAcc, maxDepth: ui.integrator === 'adaptive' ? ui.maxDepth : 0, steps,
        timestampWrites: timer.writes(2 * TIMER_STEP, 2 * TIMER_STEP + 1),
      });
      stepsSinceStats += steps;
    }
    renderer.render(encoder, sim, camera, {
      radius: ui.pointRadius * ui.size,
      minPixels: ui.size * dpr,
      brightness: ui.exposure * ui.brightness * Math.sqrt(ui.exposureBodies / Math.max(sim.count, 1024)),
      speedScale,
      massRef,
      sizeScale: ui.sizeScale,
      debrisSize: 0, // no merging here: debris is a plain speck
      units,
      trails: ui.trails,
      trailFade: ui.trailFade,
      timer,
      timerPair: TIMER_RENDER,
    });
    timer.resolve(encoder, steps);
    device.queue.submit([encoder.finish()]);
    timer.collect();

    frames++;
    const interval = now - lastFrame;
    lastFrame = now;
    intervals.push(interval);
    worstFrame = Math.max(worstFrame, interval);
    bestFrame = Math.min(bestFrame, interval);
    const elapsed = now - lastStats;
    if (elapsed > 500) {
      poll();
      const fps = (frames * 1000) / elapsed;
      const sps = (stepsSinceStats * 1000) / elapsed;
      const dropped = intervals.filter((x) => x > bestFrame * 1.5).length;
      const st = levelStats;
      const sets = st && st.deepest > 0 ? st.maxSet.slice(1).join(' · ') : 'none';
      const drift = E0 !== null && E !== null && E0 !== 0 ? Math.abs((E - E0) / E0).toExponential(1)
        : sim.count > ui.energyMaxBodies ? `(n > ${ui.energyMaxBodies})` : '…';
      statsEl.textContent =
        `FPS          ${fps.toFixed(1)}  (worst ${worstFrame.toFixed(0)} ms)\n` +
        `Dropped      ${dropped} of ${intervals.length} frames\n` +
        `Bodies       ${sim.count.toLocaleString()}\n` +
        `Steps/s      ${sps.toFixed(0)} (base steps)\n` +
        (timer.enabled
          ? `GPU step     ${timer.stepMs.toFixed(2)} ms\n` + `GPU render   ${timer.ms[TIMER_RENDER].toFixed(2)} ms/frame\n`
          : 'GPU timing   unavailable\n') +
        (ui.integrator === 'adaptive'
          ? `Fast sets    ${sets} (largest per level)\n` +
            `Levels       ${st ? st.deepest : '…'} deep, ${sim.levels} dispatched\n`
          : '') +
        (st?.overflows ? `Stack full   ${st.overflows}×\n` : '') +
        `Energy drift ${drift}\n` +
        `Sim time     ${formatTime(sim.time)}\n` +
        `Sim speed    ${simSpeed(sim.time, elapsed)}`;
      frames = 0;
      stepsSinceStats = 0;
      worstFrame = 0;
      bestFrame = Infinity;
      intervals = [];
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
