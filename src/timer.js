// GPU pass timing via timestamp queries (if the adapter supports them).
// `pairs` begin/end query pairs: pair p uses query indices 2p and 2p+1.
// Main page: pair 0 = compute pass, pair 1 = render passes.
// Results arrive a few frames late and are smoothed; a pair that wasn't
// written in a frame keeps its previous value.
export class GpuTimer {
  constructor(device, pairs = 2) {
    this.device = device;
    this.enabled = device.features.has('timestamp-query');
    this.pairs = pairs;
    this.ms = new Array(pairs).fill(0);
    this.stepMs = 0; // smoothed GPU cost of one simulation step (from pair 0 / steps)
    this.generation = 0;
    if (!this.enabled) return;
    this.size = pairs * 16;
    this.querySet = device.createQuerySet({ type: 'timestamp', count: pairs * 2 });
    this.resolveBuffer = device.createBuffer({
      size: this.size,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    this.free = [];
    this.inFlight = 0;
  }

  get computeMs() {
    return this.ms[0];
  }
  get renderMs() {
    return this.ms[1];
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
    this.generation++;
  }

  // Call at the end of encoding. steps: simulation steps in this frame's compute pass (0 if none).
  // tag: passed back to onSample(tag, rawMs, steps) with this frame's raw pair durations.
  resolve(encoder, steps, tag = -1) {
    if (!this.enabled || this.inFlight >= 3) return;
    const buf =
      this.free.pop() ??
      this.device.createBuffer({ size: this.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    encoder.resolveQuerySet(this.querySet, 0, this.pairs * 2, this.resolveBuffer, 0);
    encoder.copyBufferToBuffer(this.resolveBuffer, 0, buf, 0, this.size);
    this.pending = { buf, steps, tag, generation: this.generation };
  }

  // Call after queue.submit().
  collect() {
    const p = this.pending;
    if (!p) return;
    this.pending = null;
    this.inFlight++;
    p.buf.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(p.buf.getMappedRange());
      const raw = new Array(this.pairs).fill(0);
      for (let k = 0; k < this.pairs; k++) {
        const a = t[2 * k], b = t[2 * k + 1];
        if (b <= a) continue;
        const d = (raw[k] = Number(b - a) / 1e6);
        this.ms[k] = this.ms[k] ? this.ms[k] + 0.1 * (d - this.ms[k]) : d;
      }
      if (p.generation === this.generation) this.onSample?.(p.tag, raw, p.steps);
      const c = t[1] > t[0] ? Number(t[1] - t[0]) / 1e6 : 0;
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
