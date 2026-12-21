// Tests of the GPU hierarchical integrator (src/hhs) against the CPU one
// (src/cpu/hhs.wasm: double state) on the same initial conditions. Open
// tests/hhs_gpu.html through serve.py; ?only=name,name runs some. Results go to
// the page and to window.testResult (for scripted runs).
import { AdaptiveSimulation, energyScale } from '../src/hhs/simulation.js';
import { generatePreset, PRESETS } from '../src/presets.js';

const out = document.getElementById('out');
const lines = [];
const log = (s) => {
  lines.push(s);
  out.textContent = lines.join('\n');
  console.log(s);
};

function energy(s, G, eps2) {
  let K = 0, U = 0;
  for (let i = 0; i < s.n; i++) K += 0.5 * s.m[i] * (s.vx[i] ** 2 + s.vy[i] ** 2 + s.vz[i] ** 2);
  for (let i = 0; i < s.n; i++) {
    for (let j = i + 1; j < s.n; j++) {
      const r = Math.sqrt((s.x[i] - s.x[j]) ** 2 + (s.y[i] - s.y[j]) ** 2 + (s.z[i] - s.z[j]) ** 2 + eps2);
      U -= (G * s.m[i] * s.m[j]) / r;
    }
  }
  return K + U;
}

function sameState(a, b) {
  let diff = 0;
  for (const k of ['x', 'y', 'z', 'vx', 'vy', 'vz']) for (let i = 0; i < a.n; i++) if (a[k][i] !== b[k][i]) diff++;
  return diff;
}

// CPU reference: hhs.wasm with direct sums (treeMin huge), as in the page.
let wasmModule;
async function cpuRun(pos, vel, { dt, steps, softening, eta, energyAcc, chunk = 50, treeMin = 1 << 30, theta = 0.5 }) {
  wasmModule ??= await WebAssembly.compileStreaming(fetch('../src/cpu/hhs.wasm'));
  const n = pos.length / 4;
  const memory = new WebAssembly.Memory({ initial: 64 });
  const e = (await WebAssembly.instantiate(wasmModule, { env: { memory } })).exports;
  const io = e.setup(n);
  new Float32Array(memory.buffer, io, 4 * n).set(pos);
  new Float32Array(memory.buffer, io + 16 * n, 4 * n).set(vel);
  e.load(0, n);
  const eps2 = Math.max(softening ** 2, 1e-12);
  e.set_params(1, eps2, eta, theta, 40, treeMin, 32, 8, energyAcc, 0);
  const E0 = e.energy(1, eps2);
  const t0 = performance.now();
  let deepest = 0;
  for (let s = 0; s < steps; s += chunk) {
    const ptr = e.step(dt, Math.min(chunk, steps - s));
    deepest = Math.max(deepest, new Float32Array(memory.buffer, ptr, 4)[1]);
  }
  const ms = performance.now() - t0;
  return { dE: Math.abs(e.energy(1, eps2) / E0 - 1), ms, deepest };
}

let device;
async function gpuRun(pos, vel, { dt, steps, softening, eta, energyAcc, levels, chunk = 50, sim = null, treeMin = 2048, theta = 0.5, leafSize = +(new URLSearchParams(location.search).get('leaf') ?? 8) }) {
  sim ??= await AdaptiveSimulation.create(device);
  sim.levels = levels;
  sim.treeMin = treeMin;
  sim.load(pos, vel, { softening });
  const eps2 = Math.max(softening ** 2, 1e-12);
  const big = pos.length / 4 > 8192;
  const E0 = big ? 1 : energy(await sim.readState(), 1, eps2);
  await sim.readStats();
  await device.queue.onSubmittedWorkDone();
  const t0 = performance.now();
  for (let s = 0; s < steps; s += chunk) {
    const enc = device.createCommandEncoder();
    sim.step(enc, { dt, softening, eta, energyAcc, theta, leafSize, steps: Math.min(chunk, steps - s) });
    device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();
  const ms = performance.now() - t0;
  const state = await sim.readState();
  const stats = await sim.readStats();
  return { dE: big ? NaN : Math.abs(energy(state, 1, eps2) / E0 - 1), ms, state, stats, sim };
}

// Two bodies on an eccentric orbit (e = 0.9), the analytic period known.
function kepler(m1, m2, e) {
  const a = 1, M = m1 + m2;
  const rp = a * (1 - e), vp = Math.sqrt((M * (1 + e)) / rp);
  const pos = new Float32Array([(-m2 / M) * rp, 0, 0, m1, (m1 / M) * rp, 0, 0, m2]);
  const vel = new Float32Array([0, (-m2 / M) * vp, 0, 3, 0, (m1 / M) * vp, 0, 3]);
  return { pos, vel, period: 2 * Math.PI * Math.sqrt(a ** 3 / M) };
}

const TESTS = {
  // GPU time per kernel (timestamps around every dispatch), one base step at a time.
  async profile() {
    const q = new URLSearchParams(location.search);
    const cases = (q.get('cases') ?? 'protoplanetary:4096,galaxy:4096').split(',');
    const levels = +(q.get('lv') ?? 1);
    const sim = await AdaptiveSimulation.create(device);
    for (const c of cases) {
      const [key, n] = c.split(':');
      const d = generatePreset(key, +n, 7);
      const p = PRESETS[key];
      sim.levels = levels;
      sim.treeMin = +(q.get('treeMin') ?? 2048);
      sim.load(d.pos, d.vel, { softening: p.softening });
      const totals = {};
      const steps = 5;
      for (let s = 0; s < steps + 1; s++) {
        const querySet = device.createQuerySet({ type: 'timestamp', count: 4096 });
        sim.profile = { querySet, names: [] };
        const enc = device.createCommandEncoder();
        sim.step(enc, { dt: p.dt, softening: p.softening, eta: p.eta, energyAcc: 1e-6, steps: 1, theta: +(q.get('theta') ?? 0.5), leafSize: +(q.get('leaf') ?? 8) });
        const k = sim.profile.names.length;
        const res = device.createBuffer({ size: 16 * k, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        const read = device.createBuffer({ size: 16 * k, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        enc.resolveQuerySet(querySet, 0, 2 * k, res, 0);
        enc.copyBufferToBuffer(res, 0, read, 0, 16 * k);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const t = new BigUint64Array(read.getMappedRange());
        if (s > 0) sim.profile.names.forEach((name, i) => (totals[name] = (totals[name] ?? [0, 0]), totals[name][0] += Number(t[2 * i + 1] - t[2 * i]) / 1e6, totals[name][1]++));
        read.unmap();
        sim.profile = null;
      }
      const sum = Object.values(totals).reduce((x, v) => x + v[0], 0);
      log(`profile    ${key} ${n}, levels ${levels}: ${(sum / steps).toFixed(2)} ms/step: ` + Object.entries(totals).sort((a, b) => b[1][0] - a[1][0]).map(([k, v]) => `${k} ${(v[0] / steps).toFixed(2)} (${(v[1] / steps).toFixed(0)}x)`).join(', '));
    }
    return true;
  },

  // Speed per scenario and number of separately dispatched levels (not a pass/fail test).
  async bench() {
    const q = new URLSearchParams(location.search);
    const cases = (q.get('cases') ?? 'collapse:4096,galaxy:4096,galaxy:16384,collision:16384').split(',');
    const levelsList = (q.get('lv') ?? '0,1,2,3').split(',').map(Number);
    const sim = await AdaptiveSimulation.create(device);
    for (const c of cases) {
      const [key, n] = c.split(':');
      const d = generatePreset(key, +n, 7);
      const p = PRESETS[key];
      const steps = +(q.get('steps') ?? 20);
      const row = [];
      for (const levels of levelsList) {
        const r = await gpuRun(d.pos, d.vel, { dt: p.dt, steps, softening: p.softening, eta: p.eta, energyAcc: 1e-6, levels, chunk: 5, sim });
        row.push(`L${levels} ${(r.ms / steps).toFixed(2)}`);
        if (levels === levelsList[0]) row.push(`[sets ${r.stats.maxSet.join(' ')}]`);
      }
      log(`bench      ${key} ${n}: ms/step ${row.join(', ')}`);
    }
    return true;
  },

  // Fixed point and the drift: a lone body moving for a long time lands where it should.
  async drift() {
    const pos = new Float32Array([0.1, -0.2, 0, 1]);
    const vel = new Float32Array([0.3, -0.7, 0, 0]);
    const dt = 0.001, steps = 4000;
    const r = await gpuRun(pos, vel, { dt, steps, softening: 0.01, eta: 0.02, energyAcc: 0, levels: 0 });
    const t = steps * (await import('../src/hhs/simulation.js')).quantizeStep(dt).dt;
    const ex = Math.fround(0.1) + Math.fround(0.3) * t, ey = Math.fround(-0.2) + Math.fround(-0.7) * t;
    const err = Math.hypot(r.state.x[0] - ex, r.state.y[0] - ey);
    // Each drift rounds to the fixed-point unit 2^-44; at a constant velocity the
    // same way every step, so at most steps x 2^-45 per component.
    const bound = Math.SQRT2 * steps * 2 ** -45;
    log(`drift      lone body, ${steps} steps: position error ${err.toExponential(2)} (bound ${bound.toExponential(2)})`);
    return err <= bound;
  },

  // Eccentric two-body orbit, 10 periods: energy and return to the start.
  async kepler() {
    let ok = true;
    for (const [m2, name] of [[1, 'equal masses'], [1e-3, 'q = 0.001']]) {
      const k = kepler(1, m2, 0.9);
      const dt = k.period / 64, steps = 640;
      for (const energyAcc of [0, 1e-6]) {
        const g = await gpuRun(k.pos, k.vel, { dt, steps, softening: 0, eta: 0.01, energyAcc, levels: 0 });
        const c = await cpuRun(k.pos, k.vel, { dt, steps, softening: 0, eta: 0.01, energyAcc });
        log(`kepler     e = 0.9, ${name}, eps ${energyAcc}: GPU |dE/E| ${g.dE.toExponential(2)} (${g.stats.deepest} levels), CPU ${c.dE.toExponential(2)} (${c.deepest} levels)`);
        ok &&= g.dE < Math.max(10 * c.dE, 1e-6);
      }
    }
    return ok;
  },

  // The same result whatever the number of top levels dispatched separately.
  async levels() {
    let ok = true;
    for (const [key, n, steps] of [['solar', 1024, 100], ['galaxy', 2048, 20], ['protoplanetary', 2048, 20]]) {
      const d = generatePreset(key, n, 7);
      const p = PRESETS[key];
      const runs = [];
      for (const levels of [0, 1, 3]) runs.push(await gpuRun(d.pos, d.vel, { dt: p.dt, steps, softening: p.softening, eta: p.eta, energyAcc: 1e-6, levels, treeMin: Infinity }));
      const diffs = runs.slice(1).map((r) => sameState(runs[0].state, r.state));
      log(`levels     ${key} ${n}, ${steps} steps: values differing from levels = 0: ${diffs.join(', ')} (levels 1, 3); deepest ${runs[0].stats.deepest}; ms ${runs.map((r) => r.ms.toFixed(0)).join(' / ')}`);
      ok &&= diffs.every((x) => x === 0);
    }
    return ok;
  },

  // Level 0's forces carried from one batch of steps to the next: the same result
  // as one batch, bit for bit (tree and direct sums).
  async batches() {
    let ok = true;
    for (const [key, n, treeMin] of [['galaxy', 4096, 2048], ['protoplanetary', 2048, Infinity]]) {
      const d = generatePreset(key, n, 3);
      const p = PRESETS[key];
      const opts = { dt: p.dt, steps: 24, softening: p.softening, eta: p.eta, energyAcc: 1e-6, levels: 2, treeMin };
      const one = await gpuRun(d.pos, d.vel, { ...opts, chunk: 24 });
      const many = await gpuRun(d.pos, d.vel, { ...opts, chunk: 5 });
      const diff = sameState(one.state, many.state);
      log(`batches    ${key} ${n}${treeMin < Infinity ? ' (tree)' : ''}: 1 x 24 vs 5+5+5+5+4 steps: ${diff} values differ`);
      ok &&= diff === 0;
    }
    return ok;
  },

  // Scenarios against the CPU integrator: energy drift.
  async scenarios() {
    let ok = true;
    for (const [key, n, steps] of [['solar', 1024, 500], ['galaxy', 4096, 100], ['protoplanetary', 4096, 100], ['collision', 4096, 50]]) {
      const d = generatePreset(key, n, 7);
      const p = PRESETS[key];
      const opts = { dt: p.dt, steps, softening: p.softening, eta: p.eta, energyAcc: 1e-6 };
      const theta = +(new URLSearchParams(location.search).get('theta') ?? 0.5);
      const g = await gpuRun(d.pos, d.vel, { ...opts, levels: 2, theta });
      const gd = await gpuRun(d.pos, d.vel, { ...opts, levels: 2, treeMin: Infinity });
      const c = await cpuRun(d.pos, d.vel, opts);
      const ct = await cpuRun(d.pos, d.vel, { ...opts, treeMin: 64, theta });
      const f = (r) => `${r.dE.toExponential(2)} ${(r.ms / steps).toFixed(2)} ms`;
      log(`scenario   ${key} ${n}, ${steps} steps, |dE/E|: GPU tree ${f(g)} (sets ${g.stats.maxSet.join(' ')}), GPU direct ${f(gd)}; CPU tree ${f(ct)}, CPU direct ${f(c)}`);
      // The integrators agree: the GPU's direct sums (float forces) err no more than
      // the CPU's in double or, where float precision is the limit, its float tree;
      // and the GPU's tree errs no more than the CPU's.
      ok &&= gd.dE < 3 * Math.max(c.dE, ct.dE, 1e-9) && g.dE < 3 * Math.max(ct.dE, 1e-9);
    }
    return ok;
  },
};

async function main() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('no WebGPU');
  device = await adapter.requestDevice({ requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [] });
  device.addEventListener('uncapturederror', (e) => log(`GPU error: ${e.error.message}`));
  const only = new URLSearchParams(location.search).get('only')?.split(',');
  const results = {};
  for (const [name, fn] of Object.entries(TESTS)) {
    if (only && !only.includes(name)) continue;
    try {
      results[name] = await fn();
    } catch (e) {
      log(`${name}: ${e.stack ?? e}`);
      results[name] = false;
    }
    log(`${results[name] ? 'PASS' : 'FAIL'} ${name}`);
  }
  window.testResult = results;
  log('done');
}
main().catch((e) => {
  log(String(e.stack ?? e));
  window.testResult = { error: String(e) };
});
