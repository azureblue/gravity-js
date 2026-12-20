// Radix sort, pass 1: per-block stable local rank + per-block digit histogram.
// A block is SORT_BLOCK keys; each thread owns SORT_KPT consecutive keys.
// The 16 digit counters are packed as 16-bit fields in two vec4u, so one
// Hillis–Steele scan over the threads ranks all 16 digits at once.
#include "params.wgsl"
struct Pass { shift: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(1) var<uniform> pass_: Pass;
@group(0) @binding(2) var<storage, read> keysIn: array<u32>;
@group(0) @binding(3) var<storage, read_write> hist: array<u32>;
@group(0) @binding(4) var<storage, read_write> rank: array<u32>;

var<workgroup> s0: array<vec4u, WG>;
var<workgroup> s1: array<vec4u, WG>;

fn field(a: vec4u, b: vec4u, d: u32) -> u32 {
  let w = d >> 1u;
  let word = select(b[w & 3u], a[w & 3u], w < 4u);
  return (word >> ((d & 1u) * 16u)) & 0xffffu;
}

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let t = lid.x;
  let n = params.n;
  let first = wid.x * SORT_BLOCK + t * SORT_KPT;

  // Count this thread's keys per digit, and each key's rank within the thread.
  var w = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
  var digits: array<u32, SORT_KPT>;
  var inner: array<u32, SORT_KPT>;
  for (var e = 0u; e < SORT_KPT; e++) {
    let i = first + e;
    let d = (keysIn[min(i, n - 1u)] >> pass_.shift) & 15u;
    digits[e] = d;
    let sh = (d & 1u) * 16u;
    inner[e] = (w[d >> 1u] >> sh) & 0xffffu;
    if (i < n) { w[d >> 1u] += 1u << sh; }
  }
  let own0 = vec4u(w[0], w[1], w[2], w[3]);
  let own1 = vec4u(w[4], w[5], w[6], w[7]);
  s0[t] = own0;
  s1[t] = own1;
  workgroupBarrier();

  for (var off = 1u; off < WG; off <<= 1u) {
    var a = s0[t];
    var b = s1[t];
    if (t >= off) {
      a += s0[t - off];
      b += s1[t - off];
    }
    workgroupBarrier();
    s0[t] = a;
    s1[t] = b;
    workgroupBarrier();
  }

  let ex0 = s0[t] - own0; // exclusive prefix
  let ex1 = s1[t] - own1;
  for (var e = 0u; e < SORT_KPT; e++) {
    let i = first + e;
    if (i < n) { rank[i] = field(ex0, ex1, digits[e]) + inner[e]; }
  }
  if (t < 16u) {
    hist[t * params.sortBlocks + wid.x] = field(s0[(WG - 1u)], s1[(WG - 1u)], t);
  }
}
