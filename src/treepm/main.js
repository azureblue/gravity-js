// TreePM page. Same rendering, camera, presets and UI conventions as the other
// pages; the simulation is src/treepm/simulation.js.
import { TreePMSimulation } from './simulation.js';
import { Renderer } from '../renderer.js';
import { Camera2D } from '../camera2d.js';
import { GpuTimer } from '../timer.js';
import { Autotuner } from '../autotune.js';
import { PRESETS, generatePreset } from '../presets.js';
import { Settings, pageSettings, scenarioSeed, selectValue, threadCount } from '../settings.js';
import { Toolset } from '../tools.js';
import { UNITS, formatDuration, formatLength, formatRate } from '../units.js';
import { bindAdaptive, bindCheckbox, formatStep } from '../stepcontrol.js';
import { wantsCompaction } from '../compact.js';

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

// Timer pairs (first step of a frame): 0 tree, 1 PM deposit, 2 PM FFT, 3 short range + integrate; 4 render.
const TIMER_TREE = 0, TIMER_DEPOSIT = 1, TIMER_FFT = 2, TIMER_FORCE = 3, TIMER_RENDER = 4;

function fail(msg) {
  const el = $('error');
  el.textContent = msg;
  el.style.display = 'flex';
  $('panel').classList.add('hidden');
}

async function init() {
  if (!navigator.gpu) {
    fail('WebGPU is not available in this browser. Try a recent Chrome/Edge, or Firefox/Safari with WebGPU enabled.');
    return;
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    fail('No WebGPU adapter found.');
    return;
  }
  const device = await adapter.requestDevice({
    requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [],
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      // the short-range kernel binds 9 storage buffers (the default limit is 8; desktop GPUs offer more)
      maxStorageBuffersPerShaderStage: Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 16),
    },
  });
  device.lost.then((info) => fail(`WebGPU device lost: ${info.message}`));
  device.addEventListener('uncapturederror', (e) => console.error(e.error.message));

  const canvas = $('canvas');
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  const sim = await TreePMSimulation.create(device);
  const renderer = await Renderer.create(device, context, format);
  const camera = new Camera2D();
  const timer = new GpuTimer(device, 5);

  const info = adapter.info ?? {};
  const gpuName = [info.vendor, info.architecture, info.description].filter(Boolean).join(' · ') || 'unknown GPU';
  const software = adapter.isFallbackAdapter || info.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(gpuName);
  $('gpu').textContent = (software ? '⚠ Software rendering: ' : 'GPU: ') + gpuName;
  $('gpu').classList.toggle('warn', software);

  // ---------- UI state ----------
  const ui = pageSettings('treePm');
  let massRef = 1;
  let speedScale = 1;

  const presetSel = $('preset');
  for (const [key, p] of Object.entries(PRESETS)) presetSel.add(new Option(p.name, key));
  presetSel.value = ui.preset;
  selectValue($('count'), ui.count);

  const fmt = { dt: (v) => formatDuration(v, units), softening: (v) => formatLength(v, units), bodySoftening: (v) => (v > 0 ? `×${v.toFixed(2)}` : 'off'), debrisSize: (v) => `×${v >= 10 ? v.toFixed(0) : v.toPrecision(2)}`, debrisContact: (v) => `${Math.round(100 * v)}%`, budget: (v) => `${v} ms`, theta: (v) => v.toFixed(2) , sizeScale: (v) => `×${v.toPrecision(3).replace(/\.0+$|(\.\d*?)0+$/, '$1')}` };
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
  const refresh = ['dt', 'substeps', 'budget', 'theta', 'softening', 'bodySoftening', 'debrisSize', 'debrisContact', 'G', 'brightness', 'size', 'sizeScale', 'trailFade'].map(bindSlider);
  const refreshAll = () => refresh.forEach((f) => f());

  function reset({ fromPreset = true } = {}) {
    const p = PRESETS[ui.preset];
    units = UNITS[p.units] ?? UNITS.solar; // first: the readouts below show values in them
    if (fromPreset) {
      ui.dt = p.dt;
      ui.softening = p.softening;
      camera.set(p.view);
      refreshAll();
    }
    const data = generatePreset(ui.preset, ui.count, scenarioSeed(), { heavyOnly: false });
    const v = p.view;
    sim.load(data.pos, data.vel, { grid: ui.grid, box: { cx: v.cx, cy: v.cy, size: 2 * v.halfHeight * ui.boxScale }, dt: ui.dt });
    renderer.bindSimulation(sim);
    massRef = data.massRef;
    speedScale = p.speedScale;
    timer.ms.fill(0); // step cost changed: re-measure
    timer.resetStepCost();
    tuner.reset();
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
  bindAdaptive(ui, $('adaptive'));
  bindCheckbox(ui, 'collisions', $('collisions'));
  $('auto').checked = ui.autoSteps;
  $('auto').addEventListener('change', (e) => (ui.autoSteps = e.target.checked));
  // Leaf-bucket size of the short-range walk: the fastest depends on the GPU,
  // so it is measured on the running simulation (fallback without timestamps: 4).
  const variants = [1, 2, 4, 8, 16].map((leafSize) => ({ label: `leaf ${leafSize}`, leafSize }));
  const tuner = new Autotuner(variants, { fallback: 2, enabled: timer.enabled });
  timer.onSample = (tag, raw, steps) => steps > 0 && tuner.record(tag, raw[TIMER_FORCE]);
  $('theta').addEventListener('change', () => tuner.reset());
  selectValue($('grid'), ui.grid);
  $('grid').addEventListener('change', (e) => {
    ui.grid = parseInt(e.target.value, 10);
    reset({ fromPreset: false });
  });
  if (!timer.enabled) {
    ui.autoSteps = false;
    $('auto').checked = false;
    $('auto').disabled = true;
  }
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


  // ---------- Adding bodies (tools) ----------
  const isHeavy = (m) => m > 50 * massRef;
  function addBodies(pos, vel) {
    sim.append(pos, vel);
  }
  let boundVersion = -1; // rebind the renderer when the simulation reallocates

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
  // Cost of one step = tree + force of the first step in the frame (GPU-timed).
  let stepMs = 0;
  reset();
  setTrails(ui.trails);
  setPaused(ui.paused);
  if (!ui.panels) {
    $('panel').classList.add('hidden');
    tools.toggleHidden();
  }

  function stepsThisFrame() {
    const t = timer.ms;
    stepMs = t[TIMER_TREE] + t[TIMER_DEPOSIT] + t[TIMER_FFT] + t[TIMER_FORCE];
    if (!ui.autoSteps || !stepMs) return ui.substeps;
    return Math.max(1, Math.min(ui.substeps, Math.floor(ui.budget / stepMs)));
  }

  const statsEl = $('stats');
  let compacting = false; // merged bodies are being removed (stepping waits)
  let frames = 0, stepsSinceStats = 0;
  let lastStats = performance.now(), lastFrame = lastStats;
  let worstFrame = 0, bestFrame = Infinity, intervals = [];
  let wantStats = true;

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
    const steps = ui.paused || compacting ? 0 : stepsThisFrame();
    let tag = -1;
    let statsRequested = false;
    if (steps > 0) {
      const pick = tuner.next();
      tag = pick.tag;
      sim.step(encoder, { dt: ui.dt, bodySoftening: ui.bodySoftening, collisions: ui.collisions, debrisSize: ui.debrisSize, debrisContact: ui.debrisContact, units, adaptive: ui.adaptive, G: ui.G, softening: ui.softening, theta: ui.theta, substeps: steps, leafSize: pick.config.leafSize }, timer);
      sim.control.request(encoder);
      sim.soft.request(encoder);
      stepsSinceStats += steps;
      if (wantStats) statsRequested = sim.requestStats(encoder);
    }
    renderer.render(encoder, sim, camera, {
      radius: ui.pointRadius * ui.size,
      minPixels: ui.size * dpr,
      brightness: ui.exposure * ui.brightness * Math.sqrt(ui.exposureBodies / Math.max(sim.count, 1024)),
      speedScale,
      massRef,
      sizeScale: ui.sizeScale,
      debrisSize: ui.collisions ? ui.debrisSize : 0, // drawn at its collision size only when it collides
      units,
      trails: ui.trails,
      trailFade: ui.trailFade,
      timer,
      timerPair: TIMER_RENDER,
    });
    timer.resolve(encoder, steps, tag);
    device.queue.submit([encoder.finish()]);
    timer.collect();
    sim.control.collect();
    sim.soft.collect();
    // Merged-away bodies still cost their share of every step: once enough have gathered, drop them.
    if (!compacting && wantsCompaction(sim.soft.merged, sim.count)) {
      compacting = true;
      sim.compact().catch((e) => console.error('compaction:', e)).finally(() => (compacting = false));
    }
    if (statsRequested) {
      sim.collectStats();
      wantStats = false;
    }

    frames++;
    const interval = now - lastFrame;
    lastFrame = now;
    intervals.push(interval);
    worstFrame = Math.max(worstFrame, interval);
    bestFrame = Math.min(bestFrame, interval);
    const elapsed = now - lastStats;
    if (elapsed > 500) {
      const fps = (frames * 1000) / elapsed;
      const sps = (stepsSinceStats * 1000) / elapsed;
      const dropped = intervals.filter((x) => x > bestFrame * 1.5).length;
      const perBody = sim.interactionsPerBody;
      const pairs = sps * sim.count * perBody;
      const t = timer.ms;
      const step = t[TIMER_TREE] + t[TIMER_DEPOSIT] + t[TIMER_FFT] + t[TIMER_FORCE];
      const busy = step * (sps / Math.max(fps, 1e-6)) + t[TIMER_RENDER];
      statsEl.textContent =
        `FPS          ${fps.toFixed(1)}  (worst ${worstFrame.toFixed(0)} ms)\n` +
        `Dropped      ${dropped} of ${intervals.length} frames\n` +
        `Bodies       ${(sim.count - sim.soft.merged).toLocaleString()}${sim.soft.mergedTotal ? ` (${sim.soft.mergedTotal.toLocaleString()} merged)` : ''}\n` +
        `Grid         ${sim.G}², cell ${sim.cellSize.toFixed(4)}\n` +
        `Split rs     ${sim.rs.toFixed(4)}, cutoff ${sim.rcut.toFixed(3)}\n` +
        `Steps/s      ${sps.toFixed(0)}\n` +
        `Short range  ${perBody.toFixed(0)} interactions/body\n` +
        (timer.enabled
          ? `GPU tree     ${t[TIMER_TREE].toFixed(2)} ms/step\n` +
            `GPU deposit  ${t[TIMER_DEPOSIT].toFixed(2)} ms/step\n` +
            `GPU FFT      ${t[TIMER_FFT].toFixed(2)} ms/step\n` +
            `GPU short    ${t[TIMER_FORCE].toFixed(2)} ms/step\n` +
            `GPU render   ${t[TIMER_RENDER].toFixed(2)} ms/frame\n` +
            `GPU busy     ${Math.min(100, (busy * fps) / 10).toFixed(0)} %\n`
          : 'GPU timing   unavailable\n') +
        `Short walk   ${tuner.status}\n` +
        `Step         ${formatStep(sim.control.dt, ui.dt, units, ui.adaptive)}\n` +
                `Sim time     ${formatTime(sim.time)}\n` +
        `Sim speed    ${simSpeed(sim.time, elapsed)}`;
      frames = 0;
      stepsSinceStats = 0;
      worstFrame = 0;
      bestFrame = Infinity;
      intervals = [];
      lastStats = now;
      wantStats = true;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

init().catch((e) => {
  console.error(e);
  fail(String(e));
});
