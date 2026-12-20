// GPU pass timing via timestamp queries (if the adapter supports them).
// Query 0/1 bracket the compute pass, 2/3 bracket the render passes.
// Results arrive a few frames late and are smoothed.
export class GpuTimer {
  constructor(device) {
    this.device = device;
    this.enabled = device.features.has('timestamp-query');
    this.computeMs = 0;
    this.renderMs = 0;
    this.stepMs = 0; // smoothed GPU cost of one simulation step (0 = not measured yet)
    if (!this.enabled) return;
    this.querySet = device.createQuerySet({ type: 'timestamp', count: 4 });
    this.resolveBuffer = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    this.free = [];
    this.inFlight = 0;
  }

  writes(begin, end) {
    if (!this.enabled) return undefined;
    const w = { querySet: this.querySet };
    if (begin !== undefined) w.beginningOfPassWriteIndex = begin;
    if (end !== undefined) w.endOfPassWriteIndex = end;
    return w;
  }

  // The cost of a step changed (body count, mode, kernel): re-measure.
  resetStepCost() {
    this.stepMs = 0;
    this.generation = (this.generation ?? 0) + 1;
  }

  // Call at the end of encoding. steps: simulation steps in this frame's compute pass (0 if none).
  resolve(encoder, steps) {
    if (!this.enabled || this.inFlight >= 3) return;
    const buf =
      this.free.pop() ??
      this.device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    encoder.resolveQuerySet(this.querySet, 0, 4, this.resolveBuffer, 0);
    encoder.copyBufferToBuffer(this.resolveBuffer, 0, buf, 0, 32);
    this.pending = { buf, steps, generation: this.generation };
  }

  // Call after queue.submit().
  collect() {
    const p = this.pending;
    if (!p) return;
    this.pending = null;
    this.inFlight++;
    p.buf.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(p.buf.getMappedRange());
      const ms = (a, b) => (b > a ? Number(b - a) / 1e6 : 0);
      const c = p.steps > 0 ? ms(t[0], t[1]) : 0;
      const r = ms(t[2], t[3]);
      this.computeMs += 0.1 * (c - this.computeMs);
      this.renderMs += 0.1 * (r - this.renderMs);
      if (p.steps > 0 && c > 0 && p.generation === this.generation) {
        const per = c / p.steps;
        this.stepMs = this.stepMs ? this.stepMs + 0.2 * (per - this.stepMs) : per;
      }
      p.buf.unmap();
      this.free.push(p.buf);
      this.inFlight--;
    });
  }
}
