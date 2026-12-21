import { WebGLSimulation } from './simulation.js';
import { WebGLRenderer } from './renderer.js';
import { Camera2D } from '../camera2d.js';
import { PRESETS, generatePreset } from '../presets.js';
import { pageSettings, scenarioSeed, selectValue } from '../settings.js';
import { Toolset } from '../tools.js';
import { UNITS, formatDuration, formatLength, formatRate } from '../units.js';

// webgl.html: all pairs in WebGL2, for devices without WebGPU (phones) and to compare
// with the WebGPU page. Fixed time step (the adaptive step needs compute shaders).

const $ = (id) => document.getElementById(id);

let units = UNITS.solar;
const formatTime = (t) => formatDuration(t, units);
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

// GPU time of the steps, with EXT_disjoint_timer_query_webgl2 where offered (often not
// on phones and in some desktop browsers). Queries come back a few frames later.
class StepTimer {
  constructor(gl) {
    this.gl = gl;
    this.ext = gl.getExtension('EXT_disjoint_timer_query_webgl2');
    this.pending = [];
    this.stepMs = 0;
  }
  get enabled() {
    return !!this.ext;
  }
  begin() {
    if (!this.ext || this.pending.length > 4) return null;
    const q = this.gl.createQuery();
    this.gl.beginQuery(this.ext.TIME_ELAPSED_EXT, q);
    return q;
  }
  end(q, steps) {
    if (!q) return;
    this.gl.endQuery(this.ext.TIME_ELAPSED_EXT);
    this.pending.push({ q, steps });
  }
  collect() {
    const gl = this.gl;
    if (!this.ext) return;
    const disjoint = gl.getParameter(this.ext.GPU_DISJOINT_EXT);
    while (this.pending.length) {
      const { q, steps } = this.pending[0];
      if (!gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) break;
      const ns = gl.getQueryParameter(q, gl.QUERY_RESULT);
      gl.deleteQuery(q);
      this.pending.shift();
      if (disjoint || steps === 0) continue;
      const ms = ns / 1e6 / steps;
      this.stepMs = this.stepMs ? this.stepMs + 0.2 * (ms - this.stepMs) : ms;
    }
  }
  reset() {
    this.stepMs = 0;
  }
}

function init() {
  const canvas = $('canvas');
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, premultipliedAlpha: false, powerPreference: 'high-performance' });
  if (!gl) {
    fail('WebGL2 is not available in this browser.');
    return;
  }
  if (!gl.getExtension('EXT_color_buffer_float')) {
    fail('This device cannot render to float textures (EXT_color_buffer_float), which the simulation needs.');
    return;
  }
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  const gpuName = (dbg && gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)) || gl.getParameter(gl.RENDERER);
  const software = /swiftshader|llvmpipe|software/i.test(gpuName);
  $('gpu').textContent = (software ? '⚠ Software rendering: ' : 'GPU: ') + gpuName;
  $('gpu').classList.toggle('warn', software);

  const sim = new WebGLSimulation(gl);
  const renderer = new WebGLRenderer(gl);
  const camera = new Camera2D();
  const timer = new StepTimer(gl);
  canvas.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    fail('The WebGL context was lost (the GPU reset, or the step took too long: try fewer bodies).');
  });

  // ---------- UI state ----------
  const ui = pageSettings('webgl');
  let massRef = 1;
  let speedScale = 1;

  const presetSel = $('preset');
  for (const [key, p] of Object.entries(PRESETS)) presetSel.add(new Option(p.name, key));
  presetSel.value = ui.preset;
  selectValue($('count'), ui.count);

  const fmt = {
    dt: (v) => formatDuration(v, units),
    softening: (v) => formatLength(v, units), bodySoftening: (v) => (v > 0 ? `×${v.toFixed(2)}` : 'off'), debrisSize: (v) => `×${v >= 10 ? v.toFixed(0) : v.toPrecision(2)}`, debrisContact: (v) => `${Math.round(100 * v)}%`,
    budget: (v) => `${v} ms`,
    sizeScale: (v) => `×${v.toPrecision(3).replace(/\.0+$|(\.\d*?)0+$/, '$1')}`,
  };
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
    units = UNITS[p.units] ?? UNITS.solar;
    if (fromPreset) {
      ui.dt = p.dt;
      ui.softening = p.softening;
      camera.set(p.view);
      refreshAll();
    }
    const data = generatePreset(ui.preset, ui.count, scenarioSeed(), { heavyOnly: false });
    sim.load(data.pos, data.vel, units);
    massRef = data.massRef;
    speedScale = p.speedScale;
    timer.reset();
    autoSteps = 1;
    renderer.clearNextFrame = true;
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
  $('collisions').checked = ui.collisions;
  $('collisions').addEventListener('change', (e) => (ui.collisions = e.target.checked));
  $('auto').checked = ui.autoSteps;
  $('auto').addEventListener('change', (e) => (ui.autoSteps = e.target.checked));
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

  const tools = new Toolset({
    canvas,
    camera,
    onAdd: (pos, vel) => sim.append(pos, vel),
    onViewChange: () => (renderer.clearNextFrame = true),
    softening: () => ui.softening,
    units: () => units,
  });

  // ---------- main loop ----------
  let autoSteps = 1; // steps per frame chosen by Auto
  reset();
  setTrails(ui.trails);
  setPaused(ui.paused);
  if (!ui.panels) {
    $('panel').classList.add('hidden');
    tools.toggleHidden();
  }

  // Auto steps: from the measured GPU time per step where the timer extension is offered;
  // otherwise one more step while the frame rate holds, fewer when frames come late.
  // The display interval: a low percentile of recent frame intervals (one odd short
  // frame must not make every normal one look late).
  const recent = [];
  let calm = 0;
  function stepsThisFrame(interval) {
    if (!ui.autoSteps) return ui.substeps;
    if (timer.enabled) {
      if (!timer.stepMs) return 1;
      return Math.max(1, Math.min(ui.substeps, Math.floor(ui.budget / timer.stepMs)));
    }
    recent.push(interval);
    if (recent.length > 120) recent.shift();
    const display = [...recent].sort((a, b) => a - b)[Math.floor(recent.length * 0.2)];
    if (recent.length >= 10 && interval > 1.4 * display) {
      autoSteps = Math.max(1, Math.floor(autoSteps * 0.75));
      calm = 0;
    } else if (++calm > 15) {
      autoSteps = Math.min(ui.substeps, autoSteps + 1);
      calm = 0;
    }
    return Math.min(autoSteps, ui.substeps);
  }

  const statsEl = $('stats');
  let frames = 0;
  let stepsSinceStats = 0;
  let lastStats = performance.now();
  let lastFrame = lastStats;
  let worstFrame = 0;
  let lastSteps = 0;

  function frame(now) {
    const interval = now - lastFrame;
    lastFrame = now;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    renderer.resize(w, h);
    camera.update(w / h);

    timer.collect();
    const steps = ui.paused ? 0 : stepsThisFrame(interval);
    if (steps > 0) {
      const q = timer.begin();
      sim.step({ dt: ui.dt, G: ui.G, softening: ui.softening, substeps: steps, bodySoftening: ui.bodySoftening, collisions: ui.collisions, debrisSize: ui.debrisSize, debrisContact: ui.debrisContact });
      timer.end(q, steps);
      stepsSinceStats += steps;
    }
    lastSteps = steps;
    renderer.render(sim, camera, {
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
    });

    frames++;
    worstFrame = Math.max(worstFrame, interval);
    const elapsed = now - lastStats;
    if (elapsed > 500) {
      const fps = (frames * 1000) / elapsed;
      const sps = (stepsSinceStats * 1000) / elapsed;
      const pairs = sps * sim.count * sim.count;
      statsEl.textContent =
        `FPS          ${fps.toFixed(1)}  (worst ${worstFrame.toFixed(0)} ms)\n` +
        `Bodies       ${sim.count.toLocaleString()}\n` +
        `Steps/s      ${sps.toFixed(0)}  (${lastSteps}/frame)\n` +
        `Interactions ${pairs >= 1e9 ? (pairs / 1e9).toFixed(2) + ' G' : (pairs / 1e6).toFixed(1) + ' M'}/s\n` +
        (timer.enabled ? `Step cost    ${timer.stepMs ? timer.stepMs.toFixed(2) + ' ms' : '…'}\n` : 'GPU timing   unavailable\n') +
        `Step         ${formatDuration(ui.dt, units)} (fixed)\n` +
        `Sim time     ${formatTime(sim.time)}\n` +
        `Sim speed    ${simSpeed(sim.time, elapsed)}`;
      frames = 0;
      stepsSinceStats = 0;
      worstFrame = 0;
      lastStats = now;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

try {
  init();
} catch (e) {
  console.error(e);
  fail(String(e.message ?? e));
}
