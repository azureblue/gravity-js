// Removing merged-away bodies. A body absorbed on contact (bodysoftening.js) stays in the
// buffers, massless and undrawn, but still costs its share of every step; once enough have
// gathered, the state is read back, the dead are dropped (keeping the order, so the heavy
// bodies stay first) and the rest reloaded, with the sim time and step kept.

// Compact when this many bodies are dead: at least COMPACT_MIN, and COMPACT_SHARE of all.
const COMPACT_MIN = 1024;
const COMPACT_SHARE = 0.05;

export function wantsCompaction(dead, count) {
  return dead >= Math.max(COMPACT_MIN, COMPACT_SHARE * count);
}

// The living bodies of pos/vel (n bodies, 4 floats each): dead ones have type -1. heavy: the
// number of leading bodies that are heavy; returns how many of those live.
export function filterAlive(pos, vel, n, heavy = 0) {
  let alive = 0, heavyAlive = 0;
  for (let i = 0; i < n; i++) if (vel[4 * i + 3] > -0.5) alive++;
  const p = new Float32Array(4 * alive), v = new Float32Array(4 * alive);
  for (let i = 0, k = 0; i < n; i++) {
    if (!(vel[4 * i + 3] > -0.5)) continue;
    p.set(pos.subarray(4 * i, 4 * i + 4), 4 * k);
    v.set(vel.subarray(4 * i, 4 * i + 4), 4 * k);
    if (i < heavy) heavyAlive++;
    k++;
  }
  return { pos: p, vel: v, heavy: heavyAlive, alive };
}

// GPU simulations: reads the state back, drops the dead and calls reload(pos, vel, heavy),
// which must load them (the sim's own load); then the step control's clock and the merge
// count are restored. sim: posBuffers[current], velBuffer, count, heavy?, control, soft.
export async function compactSim(sim, reload) {
  const device = sim.device;
  const n = sim.count;
  const control = sim.control;
  const read = device.createBuffer({ size: 32 * n + control.buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(sim.posBuffers[sim.current], 0, read, 0, 16 * n);
  encoder.copyBufferToBuffer(sim.velBuffer, 0, read, 16 * n, 16 * n);
  encoder.copyBufferToBuffer(control.buffer, 0, read, 32 * n, control.buffer.size);
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const all = read.getMappedRange().slice(0);
  read.unmap();
  read.destroy();
  const pos = new Float32Array(all, 0, 4 * n), vel = new Float32Array(all, 16 * n, 4 * n);
  const kept = filterAlive(pos, vel, n, sim.heavy ?? 0);
  const merged = sim.soft.mergedTotal;
  reload(kept.pos, kept.vel, kept.heavy);
  control.restore(all.slice(32 * n));
  sim.soft.mergedEarlier = merged;
}
