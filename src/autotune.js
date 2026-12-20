// Online autotuner. Every candidate computes a valid step, so instead of a
// separate benchmark the simulation just runs: for the first frames each frame
// uses the next candidate, its GPU time (from timestamp queries) is recorded,
// and once every candidate has enough samples the fastest is kept.
// Without timestamp queries the fallback candidate is used.
export class Autotuner {
  // candidates: [{ label, ...config }]; fallback: index used without timing.
  constructor(candidates, { fallback = 0, warmup = 2, samples = 4, enabled = true } = {}) {
    this.candidates = candidates;
    this.fallback = fallback;
    this.warmup = warmup; // first samples per candidate are dropped (pipeline creation, caches)
    this.samples = samples;
    this.enabled = enabled;
    this.reset();
  }

  reset() {
    this.seen = this.candidates.map(() => 0);
    this.times = this.candidates.map(() => []);
    this.frame = 0;
    this.best = this.fallback;
    this.tuning = this.enabled && this.candidates.length > 1;
  }

  // Candidate for this frame: { config, tag } (tag goes to GpuTimer.resolve).
  next() {
    if (!this.tuning) return { config: this.candidates[this.best], tag: -1 };
    const i = this.frame++ % this.candidates.length;
    return { config: this.candidates[i], tag: i };
  }

  // ms: GPU time per step measured for the frame that used candidate `tag`.
  record(tag, ms) {
    if (!this.tuning || tag < 0 || !(ms > 0)) return;
    if (this.seen[tag]++ < this.warmup) return;
    this.times[tag].push(ms);
    if (this.times.every((t) => t.length >= this.samples)) {
      const median = (t) => t.slice().sort((a, b) => a - b)[t.length >> 1];
      const m = this.times.map(median);
      this.best = m.indexOf(Math.min(...m));
      this.results = m;
      this.tuning = false;
    }
  }

  get status() {
    if (this.tuning) {
      const done = this.times.reduce((a, t) => a + Math.min(t.length, this.samples), 0);
      return `tuning ${done}/${this.candidates.length * this.samples}`;
    }
    return this.candidates[this.best].label + (this.results ? ' (auto)' : '');
  }
}
