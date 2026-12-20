// One CPU Barnes–Hut worker: every step it builds the whole tree from all
// positions (no shared memory; the build is O(n) and runs in parallel in every
// worker) and computes accelerations for its range of the sorted bodies.
let inst, mem, n, posOff, workOff, idxOff, accOff;

const align = (x) => (x + 15) & ~15;
const MIN_PAGES = 16; // the module's imported memory has a linker-set minimum

onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    n = m.n;
    const probe = new WebAssembly.Instance(m.module, { env: { memory: new WebAssembly.Memory({ initial: MIN_PAGES }) } });
    posOff = align(probe.exports.__heap_base.value);
    workOff = align(posOff + 16 * n);
    idxOff = align(workOff + probe.exports.workspace_bytes(n));
    accOff = align(idxOff + 4 * n);
    mem = new WebAssembly.Memory({ initial: Math.max(MIN_PAGES, Math.ceil((accOff + 16 * n) / 65536)) });
    inst = new WebAssembly.Instance(m.module, { env: { memory: mem } });
    postMessage({ type: 'ready' });
  } else if (m.type === 'step') {
    new Float32Array(mem.buffer).set(m.pos, posOff / 4);
    const t0 = performance.now();
    inst.exports.build(posOff, n, workOff, m.leaf);
    const t1 = performance.now();
    const interactions = inst.exports.forces(m.first, m.count, m.theta, m.eps2, m.group, idxOff, accOff);
    const t2 = performance.now();
    const idx = new Uint32Array(mem.buffer, idxOff, m.count).slice();
    const acc = new Float32Array(mem.buffer, accOff, 4 * m.count).slice();
    postMessage({ type: 'done', idx, acc, interactions, buildMs: t1 - t0, forceMs: t2 - t1 }, [idx.buffer, acc.buffer]);
  }
};
