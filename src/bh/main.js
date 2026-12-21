// Barnes–Hut page. Same rendering, camera, presets and UI conventions as the
// all-pairs page (src/main.js); the simulation is src/bh/simulation.js.
import { BarnesHutSimulation } from './simulation.js';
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

// Timer pairs: 0 = tree build, 1 = force (both for the first step of a frame), 2 = render.
const TIMER_TREE = 0, TIMER_FORCE = 1, TIMER_RENDER = 2;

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

  const sim = await BarnesHutSimulation.create(device);
  const renderer = await Renderer.create(device, context, format);
  const camera = new Camera2D();
  const timer = new GpuTimer(device, 3);

  const info = adapter.info ?? {};
  const gpuName = [info.vendor, info.architecture, info.description].filter(Boolean).join(' · ') || 'unknown GPU';
  const software = adapter.isFallbackAdapter || info.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(gpuName);
  $('gpu').textContent = (software ? '⚠ Software rendering: ' : 'GPU: ') + gpuName;
  $('gpu').classList.toggle('warn', software);

  // ---------- UI state ----------
  const ui = pageSettings('barnesHut');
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
    sim.load(data.pos, data.vel, ui.dt);
    renderer.bindSimulation(sim);
    massRef = data.massRef;
    speedScale = p.speedScale;
    timer.ms.fill(0); // step cost changed: re-measure
    timer.resetStepCost();
    tuner.reset(); // the best traversal depends on body count and distribution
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
  // Traversal variants: which is fastest depends on the GPU (divergence,
  // scratch memory, shared-memory atomics), so it is measured, not assumed.
  const variants = [
    ...[1, 4, 8, 16].map((leafSize) => ({ label: `ropes, leaf ${leafSize}`, traversal: 'ropes', leafSize })),
    { label: 'per-body stack', traversal: 'stack', leafSize: 8 },
    { label: 'per group', traversal: 'group', leafSize: 8 },
  ];
  const fixed = { ropes: variants[2], stack: variants[4], group: variants[5] };
  const tuner = new Autotuner(variants, { fallback: 2, enabled: timer.enabled });
  timer.onSample = (tag, raw, steps) => steps > 0 && tuner.record(tag, raw[TIMER_FORCE]);
  $('traversal').value = ui.traversal;
  $('traversal').addEventListener('change', (e) => {
    ui.traversal = e.target.value;
    if (ui.traversal === 'auto') tuner.reset();
    timer.ms.fill(0);
  });
  // Retune when θ settles: it changes how much work each variant does.
  $('theta').addEventListener('change', () => ui.traversal === 'auto' && tuner.reset());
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
    stepMs = timer.ms[TIMER_TREE] + timer.ms[TIMER_FORCE];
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
      const pick = ui.traversal === 'auto' ? tuner.next() : { config: fixed[ui.traversal], tag: -1 };
      tag = pick.tag;
      const { traversal, leafSize } = pick.config;
      sim.step(encoder, { dt: ui.dt, bodySoftening: ui.bodySoftening, collisions: ui.collisions, debrisSize: ui.debrisSize, debrisContact: ui.debrisContact, units, adaptive: ui.adaptive, G: ui.G, softening: ui.softening, theta: ui.theta, substeps: steps, traversal, leafSize }, timer);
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
      const busy = (t[TIMER_TREE] + t[TIMER_FORCE]) * (sps / Math.max(fps, 1e-6)) + t[TIMER_RENDER];
      statsEl.textContent =
        `FPS          ${fps.toFixed(1)}  (worst ${worstFrame.toFixed(0)} ms)\n` +
        `Dropped      ${dropped} of ${intervals.length} frames\n` +
        `Bodies       ${(sim.count - sim.soft.merged).toLocaleString()}${sim.soft.mergedTotal ? ` (${sim.soft.mergedTotal.toLocaleString()} merged)` : ''}\n` +
        `Steps/s      ${sps.toFixed(0)}\n` +
        `Per body     ${perBody.toFixed(0)} interactions` +
        (perBody > 0 ? ` (${(sim.count / perBody).toFixed(0)}x fewer)` : '') +
        `\nInteractions ${pairs >= 1e9 ? (pairs / 1e9).toFixed(2) + ' G' : (pairs / 1e6).toFixed(1) + ' M'}/s\n` +
        (timer.enabled
          ? `GPU tree     ${t[TIMER_TREE].toFixed(2)} ms/step\n` +
            `GPU force    ${t[TIMER_FORCE].toFixed(2)} ms/step\n` +
            `GPU render   ${t[TIMER_RENDER].toFixed(2)} ms/frame\n` +
            `GPU busy     ${Math.min(100, (busy * fps) / 10).toFixed(0)} %\n`
          : 'GPU timing   unavailable\n') +
        `Traversal    ${ui.traversal === 'auto' ? tuner.status : fixed[ui.traversal].label}\n` +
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
