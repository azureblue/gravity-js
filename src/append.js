// Adding bodies to GPU simulations at runtime.
//
// Body buffers have spare capacity (doubling), so appending is a writeBuffer at
// the end and only occasionally a reallocation. Some solvers need their heavy
// bodies first (all-pairs "heavy only" mode, particle-mesh direct sums): a new
// heavy body is written at index `heavy` and the body that was there moves to
// the end (via a scratch buffer: WebGPU can't copy within one buffer).

export function grownCapacity(needed, current = 0) {
  let c = Math.max(1024, current);
  while (c < needed) c *= 2;
  return c;
}

// Copies the first `count` bodies of the old buffers into the new ones.
export function copyBodies(device, pairs, count) {
  if (count === 0) return;
  const encoder = device.createCommandEncoder();
  for (const [src, dst] of pairs) encoder.copyBufferToBuffer(src, 0, dst, 0, 16 * count);
  device.queue.submit([encoder.finish()]);
}

// Writes k new bodies (pos/vel: Float32Array(4k)) after `count` existing ones.
// posBuffers: every buffer that holds current positions; isHeavy(mass): whether a
// new body must be kept among the first `heavy` ones (omit to append all at the end).
// Capacity must already suffice. Returns the new heavy count.
export function appendBodies(device, { posBuffers, velBuffer, count, heavy = 0, pos, vel, isHeavy = null, scratch = null }) {
  const k = pos.length / 4;
  const heavyIdx = [];
  const lightIdx = [];
  for (let i = 0; i < k; i++) (isHeavy && isHeavy(pos[4 * i + 3]) ? heavyIdx : lightIdx).push(i);

  // Light bodies: one contiguous block at the end.
  if (lightIdx.length > 0) {
    const lp = new Float32Array(4 * lightIdx.length);
    const lv = new Float32Array(4 * lightIdx.length);
    lightIdx.forEach((i, j) => {
      lp.set(pos.subarray(4 * i, 4 * i + 4), 4 * j);
      lv.set(vel.subarray(4 * i, 4 * i + 4), 4 * j);
    });
    for (const b of posBuffers) device.queue.writeBuffer(b, 16 * count, lp);
    device.queue.writeBuffer(velBuffer, 16 * count, lv);
    count += lightIdx.length;
  }

  // Heavy bodies: displace body `heavy` to the end, then write the new one there.
  for (const i of heavyIdx) {
    if (heavy < count) {
      const encoder = device.createCommandEncoder();
      for (const b of posBuffers) {
        encoder.copyBufferToBuffer(b, 16 * heavy, scratch, 0, 16);
        encoder.copyBufferToBuffer(scratch, 0, b, 16 * count, 16);
      }
      encoder.copyBufferToBuffer(velBuffer, 16 * heavy, scratch, 0, 16);
      encoder.copyBufferToBuffer(scratch, 0, velBuffer, 16 * count, 16);
      device.queue.submit([encoder.finish()]);
    }
    for (const b of posBuffers) device.queue.writeBuffer(b, 16 * heavy, pos, 4 * i, 4);
    device.queue.writeBuffer(velBuffer, 16 * heavy, vel, 4 * i, 4);
    heavy++;
    count++;
  }
  return heavy;
}

export function makeScratch(device) {
  return device.createBuffer({ label: 'append scratch', size: 16, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
}
