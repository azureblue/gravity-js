// All-pairs gravity with workgroup-shared tiles (GPU Gems 3, ch. 31 style).
//
// Constants from JavaScript (withConsts):
//   WG     workgroup size
//   BPT    bodies per thread: each shared-memory read is reused for BPT bodies
//   UNROLL tile entries per inner iteration (~4 independent interactions in flight)
//
// The workgroup cooperatively loads tiles of WG source bodies into shared
// memory; each invocation accumulates the pull of every tile body on its BPT
// bodies (base + b * WG). Only the first `params.sources` bodies attract
// anything: in "all pairs" mode sources == count; in "heavy only" mode the
// heavy bodies are stored first and sources == their number (cost N * sources).
//
// Integration is symplectic Euler (kick then drift), equivalent to leapfrog. The
// step (dt, and the kick (previous dt + dt) / 2) comes from the clock, which the
// adaptive step control sets (src/stepcontrol.js).

struct Params {
  _dt: f32,
  G: f32,
  eps2: f32,
  count: u32,
  sources: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> posIn: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> posOut: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> vel: array<vec4f>;
#include "step.wgsl"
@group(0) @binding(4) var<storage, read> clock: StepClock;

var<workgroup> tile: array<vec4f, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3u,
        @builtin(local_invocation_id) lid: vec3u) {
  let n = params.count;
  let ns = params.sources;
  let eps2 = params.eps2;
  let base = wid.x * (WG * BPT) + lid.x;

  var p: array<vec4f, BPT>;
  var a: array<vec3f, BPT>;
  for (var b = 0u; b < BPT; b++) {
    let i = base + b * WG;
    p[b] = select(vec4f(0.0), posIn[min(i, n - 1u)], i < n);
    a[b] = vec3f(0.0);
  }

  for (var t = 0u; t < ns; t += WG) {
    // Slots past the last source get mass 0 and contribute nothing.
    let j = t + lid.x;
    tile[lid.x] = select(vec4f(0.0), posIn[min(j, n - 1u)], j < ns);
    workgroupBarrier();

    // Only loop over the filled part of the tile (rounded up to UNROLL).
    let cnt = (min(WG, ns - t) + UNROLL - 1u) & ~(UNROLL - 1u);
    for (var k = 0u; k < cnt; k += UNROLL) {
      for (var u = 0u; u < UNROLL; u++) {
        let q = tile[k + u];
        for (var b = 0u; b < BPT; b++) {
          let d = q.xyz - p[b].xyz;
          let r = inverseSqrt(dot(d, d) + eps2); // self: d = 0 -> no force
          a[b] += d * (q.w * r * r * r);
        }
      }
    }
    workgroupBarrier();
  }

  let kick = params.G * clock.kick;
  for (var b = 0u; b < BPT; b++) {
    let i = base + b * WG;
    if (i < n) {
      let vi = vel[i];
      let v = vi.xyz + a[b] * kick;
      vel[i] = vec4f(v, vi.w); // w: body type (drawing only), carried along
      posOut[i] = vec4f(p[b].xyz + v * clock.dt, p[b].w);
    }
  }
}
