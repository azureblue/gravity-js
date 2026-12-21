// The hierarchical integrator (src/cpu/hhs_wasm.cpp) in a Web Worker. The
// worker owns the bodies (double precision, in WebAssembly memory); the page
// sends additions and step requests and draws the float copies it gets back.
// Messages are handled in order, so additions sent during a step apply after it.
//
// With threads (hhs_threads.wasm, needs cross-origin isolation) the memory is
// shared and helper workers, started here, take the tree walks' groups. Any
// change of the layout (capacity, thread count) starts over with a new memory,
// instance and helpers: the helpers' stacks are part of the layout.
const MAX_PAGES = 32768; // 2 GiB: hhs_threads.wasm's --max-memory
let modules, ex, mem, io = 0, capacity = 0, threads = 1, helpers = [];

const view = () => ({
  pos: new Float32Array(mem.buffer, io, 4 * capacity),
  vel: new Float32Array(mem.buffer, io + 16 * capacity, 4 * capacity),
});

// The bodies (and their radii) to keep over a restart, or null.
function copyBodies() {
  const n = ex ? ex.count() : 0;
  if (n === 0) return null;
  ex.store();
  const v = view();
  return { pos: v.pos.slice(0, 4 * n), vel: v.vel.slice(0, 4 * n), rad: new Float64Array(mem.buffer, ex.radii(), n).slice() };
}

// rad: radii of the bodies (planets, stars, black holes; 0 for the rest), for the per-body softening.
function load(pos, vel, first, rad) {
  const v = view();
  v.pos.set(pos);
  v.vel.set(vel);
  ex.load(first, pos.length / 4);
  if (rad) new Float64Array(mem.buffer, ex.radii(), capacity).set(rad, first);
}


// The module's imported memory has a linker-set minimum size: try a few.
function instantiate(module, shared) {
  for (const pages of [16, 64, 256, 1024]) {
    try {
      mem = shared ? new WebAssembly.Memory({ initial: pages, maximum: MAX_PAGES, shared: true }) : new WebAssembly.Memory({ initial: pages });
      return new WebAssembly.Instance(module, { env: { memory: mem } }).exports;
    } catch (e) {
      if (!(e instanceof WebAssembly.LinkError)) throw e;
    }
  }
  throw new Error('could not instantiate the integrator');
}

// New memory, instance and helpers for `cap` bodies on `t` threads, keeping `keep`.
async function restart(cap, t, keep) {
  helpers.forEach((h) => h.terminate());
  helpers = [];
  threads = modules.threaded ? t : 1;
  const threaded = threads > 1;
  ex = instantiate(threaded ? modules.threaded : modules.single, threaded);
  capacity = cap;
  io = ex.setup(cap); // may grow the memory
  if (keep) load(keep.pos, keep.vel, 0, keep.rad);
  if (!threaded) return;
  ex.set_threads(threads);
  await Promise.all(Array.from({ length: threads - 1 }, (_, k) => new Promise((resolve, reject) => {
    const h = new Worker(new URL('./hhs_helper.js', self.location.href));
    h.onmessage = (e) => e.data.type === 'ready' && resolve();
    h.onerror = (e) => reject(new Error(`helper thread failed: ${e.message}`));
    h.postMessage({ module: modules.threaded, memory: mem, t: k + 1 });
    helpers.push(h);
  })));
}

// Messages run one at a time, in order (restarts are awaited before the next).
let queue = Promise.resolve();
onmessage = (e) => {
  queue = queue.then(() => handle(e.data)).catch((err) => postMessage({ type: 'error', message: String(err) }));
};

async function handle(m) {
  switch (m.type) {
    case 'init':
      modules = { single: m.module, threaded: m.threadedModule ?? null };
      await restart(1024, m.threads ?? 1, null);
      postMessage({ type: 'ready', threads });
      break;
    case 'load': // replaces all bodies
      await restart(m.capacity, threads, { pos: m.pos, vel: m.vel, rad: m.rad });
      break;
    case 'threads':
      await restart(capacity, m.threads, copyBodies());
      postMessage({ type: 'threads', threads });
      break;
    case 'add': {
      const n = ex.count();
      if (n + m.pos.length / 4 > capacity) await restart(m.capacity, threads, copyBodies());
      load(m.pos, m.vel, n, m.rad);
      break;
    }
    case 'step': {
      const p = m.params;
      ex.set_params(p.G, p.eps2, p.eta, p.theta, p.maxDepth, p.treeMin, p.groupSize, p.leafSize, p.energyAcc, p.bodySoft ?? 0);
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
      postMessage({ type: 'done', id: m.id, n, pos, vel, ms, steps: m.steps, stats, energy, threads }, [pos.buffer, vel.buffer]);
      break;
    }
  }
}
