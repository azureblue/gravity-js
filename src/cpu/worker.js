// One CPU worker: owns a slice [first, first + count) of the bodies (their
// velocities live in its WebAssembly memory) and computes one step of that
// slice against all n bodies per 'step' message.
let inst, mem, n, first, count, posOff, velOff, outOff, soaOff;

const align = (x) => (x + 15) & ~15;

onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    ({ n, first, count } = m);
    // Layout after the module's static data: pos (all bodies), vel and out (slice), soa scratch.
    // The module's imported memory has a minimum (stack + static data, set by the
    // linker); probe with plenty of room to read __heap_base.
    const MIN_PAGES = 16;
    const probe = new WebAssembly.Instance(m.module, { env: { memory: new WebAssembly.Memory({ initial: MIN_PAGES }) } });
    const base = align(probe.exports.__heap_base.value);
    posOff = base;
    velOff = align(posOff + 16 * n);
    outOff = align(velOff + 16 * count);
    soaOff = align(outOff + 16 * count);
    const end = soaOff + 16 * ((n + 3) & ~3);
    mem = new WebAssembly.Memory({ initial: Math.max(MIN_PAGES, Math.ceil(end / 65536)) });
    inst = new WebAssembly.Instance(m.module, { env: { memory: mem } });
    new Float32Array(mem.buffer, velOff, 4 * count).set(m.vel);
    postMessage({ type: 'ready' });
  } else if (m.type === 'step') {
    const f = new Float32Array(mem.buffer);
    f.set(m.pos, posOff / 4);
    inst.exports.step(posOff, n, first, count, velOff, outOff, soaOff, m.dt, m.G, m.eps2);
    const pos = f.slice(outOff / 4, outOff / 4 + 4 * count);
    const vel = f.slice(velOff / 4, velOff / 4 + 4 * count);
    postMessage({ type: 'done', first, pos, vel }, [pos.buffer, vel.buffer]);
  }
};
