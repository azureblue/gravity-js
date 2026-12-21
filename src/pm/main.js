// Particle-mesh page. Same rendering, camera, presets and UI conventions as the
// other pages; the simulation is src/pm/simulation.js.
import { ParticleMeshSimulation } from './simulation.js';
import { Renderer } from '../renderer.js';
import { Camera2D } from '../camera2d.js';
import { GpuTimer } from '../timer.js';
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

// Timer pairs (first step of a frame): 0 = deposit, 1 = FFT solve, 2 = forces; 3 = render.
const TIMER_DEPOSIT = 0, TIMER_FFT = 1, TIMER_FORCE = 2, TIMER_RENDER = 3;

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
    },
  });
  device.lost.then((info) => fail(`WebGPU device lost: ${info.message}`));
  device.addEventListener('uncapturederror', (e) => console.error(e.error.message));

  const canvas = $('canvas');
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  const sim = await ParticleMeshSimulation.create(device);
  const renderer = await Renderer.create(device, context, format);
  const camera = new Camera2D();
  const timer = new GpuTimer(device, 4);

  const info = adapter.info ?? {};
  const gpuName = [info.vendor, info.architecture, info.description].filter(Boolean).join(' · ') || 'unknown GPU';
  const software = adapter.isFallbackAdapter || info.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(gpuName);
  $('gpu').textContent = (software ? '⚠ Software rendering: ' : 'GPU: ') + gpuName;
  $('gpu').classList.toggle('warn', software);

  // ---------- UI state ----------
  const ui = pageSettings('particleMesh');
  let massRef = 1;
  let speedScale = 1;

  const presetSel = $('preset');
  for (const [key, p] of Object.entries(PRESETS)) presetSel.add(new Option(p.name, key));
  presetSel.value = ui.preset;
  selectValue($('count'), ui.count);

  const fmt = { dt: (v) => formatDuration(v, units), softening: (v) => formatLength(v, units), bodySoftening: (v) => (v > 0 ? `×${v.toFixed(2)}` : 'off'), debrisSize: (v) => `×${v >= 10 ? v.toFixed(0) : v.toPrecision(2)}`, debrisContact: (v) => `${Math.round(100 * v)}%`, budget: (v) => `${v} ms` , sizeScale: (v) => `×${v.toPrecision(3).replace(/\.0+$|(\.\d*?)0+$/, '$1')}` };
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
  const refresh = ['dt', 'substeps', 'budget', 'softening', 'bodySoftening', 'debrisSize', 'debrisContact', 'G', 'brightness', 'size', 'sizeScale', 'trailFade'].map(bindSlider);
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
    sim.load(data.pos, data.vel, {
      G: ui.grid,
      box: { cx: v.cx, cy: v.cy, size: 2 * v.halfHeight * ui.boxScale },
      heavy: data.heavy,
      dt: ui.dt,
    });
    renderer.bindSimulation(sim);
    massRef = data.massRef;
    speedScale = p.speedScale;
    timer.ms.fill(0); // step cost changed: re-measure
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
  // Heavy bodies (as drawn: > 50x the typical mass) are kept first, where
  // this solver treats them specially.
  const isHeavy = (m) => m > 50 * massRef;
  function addBodies(pos, vel) {
    sim.append(pos, vel, isHeavy);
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
    stepMs = timer.ms[TIMER_DEPOSIT] + timer.ms[TIMER_FFT] + timer.ms[TIMER_FORCE];
    if (!ui.autoSteps || !stepMs) return ui.substeps;
    return Math.max(1, Math.min(ui.substeps, Math.floor(ui.budget / stepMs)));
  }

  const statsEl = $('stats');
  let compacting = false; // merged bodies are being removed (stepping waits)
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
    const steps = ui.paused || compacting ? 0 : stepsThisFrame();
    if (steps > 0) {
      sim.step(encoder, { dt: ui.dt, bodySoftening: ui.bodySoftening, collisions: ui.collisions, debrisSize: ui.debrisSize, debrisContact: ui.debrisContact, units, adaptive: ui.adaptive, G: ui.G, softening: ui.softening, substeps: steps }, timer);
      sim.control.request(encoder);
      sim.soft.request(encoder);
      stepsSinceStats += steps;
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
    timer.resolve(encoder, steps);
    device.queue.submit([encoder.finish()]);
    timer.collect();
    sim.control.collect();
    sim.soft.collect();
    // Merged-away bodies still cost their share of every step: once enough have gathered, drop them.
    if (!compacting && wantsCompaction(sim.soft.merged, sim.count)) {
      compacting = true;
      sim.compact().catch((e) => console.error('compaction:', e)).finally(() => (compacting = false));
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
      const t = timer.ms;
      const step = t[TIMER_DEPOSIT] + t[TIMER_FFT] + t[TIMER_FORCE];
      const busy = step * (sps / Math.max(fps, 1e-6)) + t[TIMER_RENDER];
      statsEl.textContent =
        `FPS          ${fps.toFixed(1)}  (worst ${worstFrame.toFixed(0)} ms)\n` +
        `Dropped      ${dropped} of ${intervals.length} frames\n` +
        `Bodies       ${(sim.count - sim.soft.merged).toLocaleString()}${sim.soft.mergedTotal ? ` (${sim.soft.mergedTotal.toLocaleString()} merged)` : ''}` +
        (sim.heavy ? ` (${sim.heavy} exact)` : '') +
        `\nGrid         ${sim.G}² (FFT ${sim.N}²), cell ${sim.cellSize.toFixed(4)}\n` +
        `Steps/s      ${sps.toFixed(0)}\n` +
        (timer.enabled
          ? `GPU deposit  ${t[TIMER_DEPOSIT].toFixed(2)} ms/step\n` +
            `GPU FFT      ${t[TIMER_FFT].toFixed(2)} ms/step\n` +
            `GPU forces   ${t[TIMER_FORCE].toFixed(2)} ms/step\n` +
            `GPU render   ${t[TIMER_RENDER].toFixed(2)} ms/frame\n` +
            `GPU busy     ${Math.min(100, (busy * fps) / 10).toFixed(0)} %\n`
          : 'GPU timing   unavailable\n') +
        `Step         ${formatStep(sim.control.dt, ui.dt, units, ui.adaptive)}\n` +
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
