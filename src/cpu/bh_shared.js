// Barnes–Hut on the CPU with one WebAssembly memory shared by all workers
// (bh_shared.wasm). Needs cross-origin isolation (serve.py sends the headers).
//
// Per step: worker 0 builds the tree once (build + prepare) and releases the
// others through an Atomics barrier; every worker then computes forces for its
// range of the sorted bodies and integrates those bodies in place (forces only
// read the sorted copies, so this is race-free). Nothing is copied: the main
// thread draws straight from the shared memory.
import { grownCapacity } from '../append.js';

const align = (x) => (x + 15) & ~15;
const STACK = 64 * 1024; // per worker; every instance's __stack_pointer would start at the same address
const MAX_PAGES = 16384; // 1 GiB, the module's --max-memory

export class SharedEngine {
  static supported() {
    return globalThis.crossOriginIsolated === true;
  }

  constructor(module) {
    this.module = module;
    this.workers = [];
    this.n = 0;
    this.capacity = 0;
    this.threads = 1;
    const probe = new WebAssembly.Instance(module, {
      env: { memory: new WebAssembly.Memory({ initial: 32, maximum: MAX_PAGES, shared: true }) },
    }).exports;
    this.heapBase = align(probe.__heap_base.value);
    this.workspaceBytes = (n) => probe.workspace_bytes(n);
    this.ctxBytes = probe.ctx_bytes();
  }

  layout(cap, threads) {
    const L = { sync: this.heapBase };
    L.pos = align(L.sync + 16);
    L.vel = align(L.pos + 16 * cap);
    L.work = align(L.vel + 16 * cap);
    L.idx = align(L.work + this.workspaceBytes(cap));
    L.acc = align(L.idx + 4 * cap);
    L.ctx = align(L.acc + 16 * cap);
    L.stacks = align(L.ctx + threads * this.ctxBytes);
    L.end = L.stacks + threads * STACK;
    return L;
  }

  // New memory and workers for `capacity` bodies; `keep` = { pos, vel } to restore.
  async setup(capacity, threads, keep) {
    this.workers.forEach((w) => w.terminate());
    this.capacity = capacity;
    this.threads = threads;
    this.L = this.layout(capacity, threads);
    this.memory = new WebAssembly.Memory({ initial: Math.ceil(this.L.end / 65536), maximum: MAX_PAGES, shared: true });
    this.stepNo = 0;
    if (keep) {
      new Float32Array(this.memory.buffer, this.L.pos, keep.pos.length).set(keep.pos);
      new Float32Array(this.memory.buffer, this.L.vel, keep.vel.length).set(keep.vel);
    }
    this.workers = Array.from({ length: threads }, () => new Worker(new URL('./bh_shared_worker.js', import.meta.url)));
    await Promise.all(this.workers.map((w, t) => new Promise((resolve, reject) => {
      w.onmessage = (e) => e.data.type === 'ready' && resolve();
      w.onerror = (e) => reject(new Error(`CPU worker failed: ${e.message}`));
      w.postMessage({ type: 'init', module: this.module, memory: this.memory, L: this.L, t, T: threads });
    })));
  }

  posView() {
    return new Float32Array(this.memory.buffer, this.L.pos, 4 * this.n);
  }
  velView() {
    return new Float32Array(this.memory.buffer, this.L.vel, 4 * this.n);
  }

  async load(pos, vel, threads) {
    this.n = pos.length / 4;
    await this.setup(grownCapacity(this.n), threads, { pos, vel });
  }

  // Call only between steps.
  async add(pos, vel) {
    const k = pos.length / 4;
    if (this.n + k > this.capacity) {
      await this.setup(grownCapacity(this.n + k, this.capacity), this.threads, { pos: this.posView().slice(), vel: this.velView().slice() });
    }
    new Float32Array(this.memory.buffer, this.L.pos + 16 * this.n, 4 * k).set(pos);
    new Float32Array(this.memory.buffer, this.L.vel + 16 * this.n, 4 * k).set(vel);
    this.n += k;
  }

  // Call only between steps.
  async setThreads(threads) {
    await this.setup(this.capacity, threads, { pos: this.posView().slice(), vel: this.velView().slice() });
  }

  // params: { theta, eps2, leaf, group, kick, dt }
  step(params) {
    const step = ++this.stepNo;
    return Promise.all(this.workers.map((w) => new Promise((resolve) => {
      w.onmessage = (e) => e.data.type === 'done' && resolve(e.data);
      w.postMessage({ type: 'step', step, n: this.n, ...params });
    }))).then((rs) => ({
      buildMs: rs[0].buildMs,
      forceMs: Math.max(...rs.map((r) => r.forceMs)),
      interactions: rs.reduce((a, r) => a + r.interactions, 0),
      threads: rs.filter((r) => r.count > 0).length,
    }));
  }
}
