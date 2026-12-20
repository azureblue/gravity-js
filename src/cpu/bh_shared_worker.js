// One worker of the shared-memory CPU Barnes–Hut (see bh_shared.js).
const STACK = 64 * 1024;
let e, L, t, T, sync;

onmessage = (ev) => {
  const m = ev.data;
  if (m.type === 'init') {
    ({ L, t, T } = m);
    e = new WebAssembly.Instance(m.module, { env: { memory: m.memory } }).exports;
    e.__stack_pointer.value = L.stacks + (t + 1) * STACK; // own stack (grows down)
    sync = new Int32Array(m.memory.buffer, L.sync, 4);
    postMessage({ type: 'ready' });
  } else if (m.type === 'step') {
    const t0 = performance.now();
    let buildMs = 0;
    if (t === 0) {
      e.build(L.pos, m.n, L.work, m.leaf);
      e.prepare(m.theta);
      buildMs = performance.now() - t0;
      Atomics.store(sync, 0, m.step); // release the others
      Atomics.notify(sync, 0);
    } else {
      let v;
      while ((v = Atomics.load(sync, 0)) !== m.step) Atomics.wait(sync, 0, v);
    }
    const t1 = performance.now();
    const per = Math.ceil(m.n / T / 64) * 64; // whole groups per worker
    const first = t * per;
    const count = Math.max(0, Math.min(per, m.n - first));
    let interactions = 0;
    if (count > 0) {
      interactions = e.forces(L.ctx + t * e.ctx_bytes(), first, count, m.eps2, m.group, L.idx + 4 * first, L.acc + 16 * first);
      e.kick_drift(L.pos, L.vel, L.idx + 4 * first, L.acc + 16 * first, count, m.kick, m.dt);
    }
    postMessage({ type: 'done', buildMs, forceMs: performance.now() - t1, interactions, count });
  }
};
