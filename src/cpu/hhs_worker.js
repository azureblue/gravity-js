// The hierarchical integrator (src/cpu/hhs_wasm.cpp) in a Web Worker. The
// worker owns the bodies (double precision, in WebAssembly memory); the page
// sends additions and step requests and draws the float copies it gets back.
// Messages are handled in order, so additions sent during a step apply after it.
let ex, mem, io = 0, capacity = 0;

const view = () => ({
  pos: new Float32Array(mem.buffer, io, 4 * capacity),
  vel: new Float32Array(mem.buffer, io + 16 * capacity, 4 * capacity),
});

// Room for `cap` bodies, keeping the current ones.
function reserve(cap) {
  if (cap <= capacity) return;
  const n = ex.count();
  let keep = null;
  if (n > 0) {
    ex.store();
    const v = view();
    keep = { pos: v.pos.slice(0, 4 * n), vel: v.vel.slice(0, 4 * n) };
  }
  capacity = cap;
  io = ex.setup(cap); // may grow the memory
  if (keep) load(keep.pos, keep.vel, 0);
}

function load(pos, vel, first) {
  const v = view();
  v.pos.set(pos);
  v.vel.set(vel);
  ex.load(first, pos.length / 4);
}

// The module's imported memory has a linker-set minimum size: try a few.
function instantiate(module) {
  for (const pages of [16, 64, 256, 1024]) {
    try {
      mem = new WebAssembly.Memory({ initial: pages });
      return new WebAssembly.Instance(module, { env: { memory: mem } }).exports;
    } catch (e) {
      if (!(e instanceof WebAssembly.LinkError)) throw e;
    }
  }
  throw new Error('could not instantiate the integrator');
}

onmessage = (e) => {
  const m = e.data;
  switch (m.type) {
    case 'init':
      ex = instantiate(m.module);
      capacity = 0;
      postMessage({ type: 'ready' });
      break;
    case 'load': // replaces all bodies
      capacity = 0;
      reserve(m.capacity);
      load(m.pos, m.vel, 0);
      break;
    case 'add': {
      const n = ex.count(), add = m.pos.length / 4;
      if (n + add > capacity) reserve(m.capacity);
      load(m.pos, m.vel, n);
      break;
    }
    case 'step': {
      const p = m.params;
      ex.set_params(p.G, p.eps2, p.eta, p.theta, p.maxDepth, p.treeMin, p.groupSize, p.leafSize);
      const t0 = performance.now();
      const statsPtr = m.adaptive ? ex.step(m.dt, m.steps) : ex.leapfrog(m.dt, m.steps);
      const ms = performance.now() - t0;
      const s = new Float32Array(mem.buffer, statsPtr, 4); // the memory may have grown: fresh views
      const stats = { interactions: s[0], deepest: s[1], fastBodies: s[2], arenaBytes: s[3] };
      ex.store();
      const n = ex.count(), v = view();
      const pos = v.pos.slice(0, 4 * n), vel = v.vel.slice(0, 4 * n);
      let energy = null;
      if (m.energy) energy = ex.energy(p.G, p.eps2);
      postMessage({ type: 'done', id: m.id, n, pos, vel, ms, steps: m.steps, stats, energy }, [pos.buffer, vel.buffer]);
      break;
    }
  }
};
