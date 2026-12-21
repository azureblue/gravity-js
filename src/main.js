import { Simulation } from './simulation.js';
import { Renderer } from './renderer.js';
import { Camera2D } from './camera2d.js';
import { GpuTimer } from './timer.js';
import { Autotuner } from './autotune.js';
import { PRESETS, generatePreset } from './presets.js';
import { Settings, pageSettings, scenarioSeed, selectValue, threadCount } from './settings.js';
import { Toolset } from './tools.js';
import { UNITS, formatDuration, formatLength, formatRate } from './units.js';
import { bindAdaptive, bindCheckbox, formatStep } from './stepcontrol.js';
import { wantsCompaction } from './compact.js';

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

  const sim = await Simulation.create(device);
  const renderer = await Renderer.create(device, context, format);
  const camera = new Camera2D();
  const timer = new GpuTimer(device);

  // Show which GPU we got: a software/fallback adapter is ~100x slower.
  const info = adapter.info ?? {};
  const gpuName = [info.vendor, info.architecture, info.description].filter(Boolean).join(' · ') || 'unknown GPU';
  const software = adapter.isFallbackAdapter || info.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(gpuName);
  $('gpu').textContent = (software ? '⚠ Software rendering: ' : 'GPU: ') + gpuName;
  $('gpu').classList.toggle('warn', software);

  // ---------- UI state ----------
  const ui = pageSettings('allPairs');
  ui.heavyOnly = PRESETS[ui.preset].heavyOnly;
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
      ui.eta = p.eta;
      camera.set(p.view);
      refreshAll();
    }
    const data = generatePreset(ui.preset, ui.count, scenarioSeed(), { heavyOnly: ui.heavyOnly });
    sim.load(data.pos, data.vel, data.heavy, ui.dt);
    timer.resetStepCost();
    tuner.reset(); // the best kernel depends on body count and mode
    renderer.bindSimulation(sim);
    massRef = data.massRef;
    speedScale = p.speedScale;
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
    // Scenarios whose light bodies barely weigh anything run in heavy-only mode.
    const heavyOnly = !!PRESETS[ui.preset].heavyOnly;
    if (heavyOnly !== ui.heavyOnly) {
      ui.heavyOnly = heavyOnly;
      $('mode').value = heavyOnly ? 'heavy' : 'all';
      updateCountOptions();
    }
    reset();
  });
  $('count').addEventListener('change', (e) => {
    ui.count = parseInt(e.target.value, 10);
    reset({ fromPreset: false });
  });
  // Huge counts are only sane when just a few heavy bodies attract
  // (all pairs at 1M bodies would be 10^12 interactions per step).
  function updateCountOptions() {
    const countSel = $('count');
    for (const opt of countSel.options) opt.disabled = opt.hasAttribute('data-heavy') && !ui.heavyOnly;
    if (countSel.selectedOptions[0].disabled) {
      countSel.value = '262144';
      ui.count = 262144;
    }
  }
  $('mode').addEventListener('change', (e) => {
    ui.heavyOnly = e.target.value === 'heavy';
    updateCountOptions();
    reset({ fromPreset: false });
  });
  // Kernel variants (workgroup size x bodies per thread): which is fastest
  // depends on the GPU, so it is measured instead of assumed.
  const kernels = [];
  for (const wg of [64, 128, 256]) for (const bpt of [1, 2, 4]) kernels.push({ label: `${wg} × ${bpt}`, wg, bpt });
  const tuner = new Autotuner(kernels, { fallback: kernels.findIndex((k) => k.wg === 256 && k.bpt === 1), enabled: timer.enabled });
  timer.onSample = (tag, raw, steps) => steps > 0 && tuner.record(tag, raw[0] / steps);
  kernels.forEach((k, i) => $('kernel').add(new Option(k.label, String(i))));
  // The kernel setting: "auto" or "256x1" (workgroup size x bodies per thread).
  const fixedKernel = kernels.findIndex((k) => `${k.wg}x${k.bpt}` === ui.kernel.replace(/\s|×/g, 'x').replace(/x+/g, 'x'));
  if (ui.kernel !== 'auto' && fixedKernel < 0) console.warn(`Settings: no kernel "${ui.kernel}", using auto`);
  let kernelChoice = fixedKernel < 0 ? 'auto' : String(fixedKernel);
  $('kernel').value = kernelChoice;
  if (fixedKernel >= 0) sim.setKernel(kernels[fixedKernel].wg, kernels[fixedKernel].bpt);
  $('kernel').addEventListener('change', (e) => {
    kernelChoice = e.target.value;
    if (kernelChoice === 'auto') tuner.reset();
    else sim.setKernel(kernels[+kernelChoice].wg, kernels[+kernelChoice].bpt);
    timer.resetStepCost();
  });
  bindAdaptive(ui, $('adaptive'));
  bindCheckbox(ui, 'collisions', $('collisions'));
  $('auto').checked = ui.autoSteps;
  $('auto').addEventListener('change', (e) => (ui.autoSteps = e.target.checked));
  if (!timer.enabled) {
    // Auto needs GPU timestamps.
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
    note: (tool, mass) =>
      ui.heavyOnly && tool !== 'navigate' && !isHeavy(mass)
        ? `Gravity is "Heavy only": ${tool === 'galaxy' ? "this galaxy's disk particles" : 'bodies this light'} will feel the heavy bodies but attract nothing, not even each other. Switch Gravity to "All pairs" to make them attract.`
        : '',
  });

  // ---------- Main loop ----------
  $('mode').value = ui.heavyOnly ? 'heavy' : 'all';
  updateCountOptions();
  reset();
  setTrails(ui.trails);
  setPaused(ui.paused);
  if (!ui.panels) {
    $('panel').classList.add('hidden');
    tools.toggleHidden();
  }

  const statsEl = $('stats');
  let compacting = false; // merged bodies are being removed (stepping waits)
  let frames = 0;
  let stepsSinceStats = 0;
  let lastStats = performance.now();
  let lastFrame = lastStats;
  let worstFrame = 0;
  let bestFrame = Infinity;
  let intervals = [];

  // Steps this frame: in auto mode, as many as fit in the GPU budget (at most
  // the slider value), so the GPU keeps headroom for drawing and compositing.
  function stepsThisFrame() {
    if (!ui.autoSteps || !timer.stepMs) return ui.substeps;
    return Math.max(1, Math.min(ui.substeps, Math.floor(ui.budget / timer.stepMs)));
  }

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
    let tag = -1;
    if (kernelChoice === 'auto') {
      const pick = tuner.next();
      sim.setKernel(pick.config.wg, pick.config.bpt);
      tag = pick.tag;
    }
    const steps = ui.paused || compacting ? 0 : stepsThisFrame();
    if (steps > 0) {
      sim.step(
        encoder,
        { dt: ui.dt, eta: ui.eta, adaptive: ui.adaptive, bodySoftening: ui.bodySoftening, collisions: ui.collisions, debrisSize: ui.debrisSize, debrisContact: ui.debrisContact, units, G: ui.G, softening: ui.softening, substeps: steps, heavyOnly: ui.heavyOnly },
        timer.writes(0, 1),
      );
      sim.control.request(encoder);
      sim.soft.request(encoder);
      stepsSinceStats += steps;
    }
    renderer.render(encoder, sim, camera, {
      radius: ui.pointRadius * ui.size,
      minPixels: ui.size * dpr,
      // Keep overall image brightness roughly independent of body count.
      brightness: ui.exposure * ui.brightness * Math.sqrt(ui.exposureBodies / Math.max(sim.count, 1024)),
      speedScale,
      massRef,
      sizeScale: ui.sizeScale,
      debrisSize: ui.collisions ? ui.debrisSize : 0, // drawn at its collision size only when it collides
      units,
      trails: ui.trails,
      trailFade: ui.trailFade,
      timer,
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
      const sources = sim.sources(ui.heavyOnly);
      const pairs = sps * sim.count * sources;
      // A frame that took >1.5x the display interval means a missed refresh (visible stutter).
      const dropped = intervals.filter((x) => x > bestFrame * 1.5).length;
      const busy = timer.computeMs + timer.renderMs;
      statsEl.textContent =
        `FPS          ${fps.toFixed(1)}  (worst ${worstFrame.toFixed(0)} ms)\n` +
        `Dropped      ${dropped} of ${intervals.length} frames\n` +
        `Bodies       ${(sim.count - sim.soft.merged).toLocaleString()}${sim.soft.mergedTotal ? ` (${sim.soft.mergedTotal.toLocaleString()} merged)` : ''}` +
        (sources < sim.count ? ` (${sources} attract)` : '') +
        `\nSteps/s      ${sps.toFixed(0)}\n` +
        `Interactions ${pairs >= 1e9 ? (pairs / 1e9).toFixed(2) + ' G' : (pairs / 1e6).toFixed(1) + ' M'}/s\n` +
        (timer.enabled
          ? `GPU compute  ${timer.computeMs.toFixed(2)} ms/frame\n` +
            `GPU render   ${timer.renderMs.toFixed(2)} ms/frame\n` +
            `GPU busy     ${Math.min(100, (busy * fps) / 10).toFixed(0)} %\n` +
            `Step cost    ${timer.stepMs.toFixed(2)} ms\n`
          : 'GPU timing   unavailable\n') +
        `Kernel       ${kernelChoice === 'auto' ? tuner.status : kernels[+kernelChoice].label}\n` +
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
