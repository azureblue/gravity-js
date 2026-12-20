// One CPU Barnes–Hut worker: every step it builds the whole tree from all n
// positions (no shared memory; the build is O(n) and runs in parallel in every
// worker) and computes accelerations for its range of the sorted bodies.
// Memory is sized for `capacity` bodies at init, so n can grow up to that.
let inst, mem, posOff, workOff, idxOff, accOff, ctxOff;

const align = (x) => (x + 15) & ~15;
const MIN_PAGES = 16; // the module's imported memory has a linker-set minimum

onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    const cap = m.capacity;
    const probe = new WebAssembly.Instance(m.module, { env: { memory: new WebAssembly.Memory({ initial: MIN_PAGES }) } });
    posOff = align(probe.exports.__heap_base.value);
    workOff = align(posOff + 16 * cap);
    idxOff = align(workOff + probe.exports.workspace_bytes(cap));
    accOff = align(idxOff + 4 * cap);
    ctxOff = align(accOff + 16 * cap); // per-thread scratch (interaction list)
    mem = new WebAssembly.Memory({ initial: Math.max(MIN_PAGES, Math.ceil((ctxOff + probe.exports.ctx_bytes()) / 65536)) });
    inst = new WebAssembly.Instance(m.module, { env: { memory: mem } });
    postMessage({ type: 'ready' });
  } else if (m.type === 'step') {
    new Float32Array(mem.buffer).set(m.pos.subarray(0, 4 * m.n), posOff / 4);
    const t0 = performance.now();
    inst.exports.build(posOff, m.n, workOff, m.leaf);
    inst.exports.prepare(m.theta);
    const t1 = performance.now();
    const interactions = inst.exports.forces(ctxOff, m.first, m.count, m.eps2, m.group, idxOff, accOff);
    const t2 = performance.now();
    const idx = new Uint32Array(mem.buffer, idxOff, m.count).slice();
    const acc = new Float32Array(mem.buffer, accOff, 4 * m.count).slice();
    postMessage({ type: 'done', idx, acc, interactions, buildMs: t1 - t0, forceMs: t2 - t1 }, [idx.buffer, acc.buffer]);
  }
};
