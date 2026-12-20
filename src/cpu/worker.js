// One CPU all-pairs worker: each 'step' computes one step for a slice
// [first, first + count) of the bodies against all n. Stateless: positions and
// the slice's velocities arrive with every step, so bodies can be added at any
// time. Memory is sized for `capacity` bodies at init.
let inst, mem, base;

const align = (x) => (x + 15) & ~15;
const MIN_PAGES = 16; // the module's imported memory has a linker-set minimum

// Layout after the module's static data: pos (all bodies), vel and out (slice), soa scratch.
function layout(n, count) {
  const posOff = base;
  const velOff = align(posOff + 16 * n);
  const outOff = align(velOff + 16 * count);
  const soaOff = align(outOff + 16 * count);
  return { posOff, velOff, outOff, soaOff, end: soaOff + 16 * ((n + 3) & ~3) };
}

onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    const probe = new WebAssembly.Instance(m.module, { env: { memory: new WebAssembly.Memory({ initial: MIN_PAGES }) } });
    base = align(probe.exports.__heap_base.value);
    mem = new WebAssembly.Memory({ initial: Math.max(MIN_PAGES, Math.ceil(layout(m.capacity, m.capacity).end / 65536)) });
    inst = new WebAssembly.Instance(m.module, { env: { memory: mem } });
    postMessage({ type: 'ready' });
  } else if (m.type === 'step') {
    const { n, first, count } = m;
    const L = layout(n, count);
    const f = new Float32Array(mem.buffer);
    f.set(m.pos.subarray(0, 4 * n), L.posOff / 4);
    f.set(m.vel, L.velOff / 4);
    inst.exports.step(L.posOff, n, first, count, L.velOff, L.outOff, L.soaOff, m.dt, m.G, m.eps2);
    const pos = f.slice(L.outOff / 4, L.outOff / 4 + 4 * count);
    const vel = f.slice(L.velOff / 4, L.velOff / 4 + 4 * count);
    postMessage({ type: 'done', first, pos, vel }, [pos.buffer, vel.buffer]);
  }
};
