// Level 0 from its tree: each member's acceleration and shortest pair step, a
// stackless walk along the ropes per (sorted) body. Accepted nodes add their
// pull and a free-fall step at the nearest their bodies can be; opened leaf
// buckets add each body's pull and, where it may be below dt, the exact pair
// step (as the CPU's walk, src/integrator/tree.hpp).
#include "params.wgsl"
#include "physics.wgsl"
@group(0) @binding(1) var<storage, read> ctl: array<u32>;
@group(0) @binding(2) var<storage, read> nodes: array<vec4u>;
@group(0) @binding(3) var<storage, read> ranges: array<vec2u>;
@group(0) @binding(4) var<storage, read> posB: array<vec4f>;
@group(0) @binding(5) var<storage, read> velB: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> slotF: array<vec4f>;
#include "tree.wgsl"

// Sorted body q: its velocity, with its radius in w (velB.w holds its member index).
fn sourceVel(q: u32) -> vec4f {
  let v = velB[q];
  return vec4f(v.xyz, slotF[4u * bitcast<u32>(v.w) + 3u].w);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = levelZeroCount();
  let j = gid.x;
  if (j >= n) { return; }
  let leafBase = n - 1u;
  let pi = posB[j];
  let vb = velB[j];
  let k = bitcast<u32>(vb.w);
  let vi = vec4f(vb.xyz, slotF[4u * k + 3u].w); // w: the radius (pairEps2)
  let need = P.dt;
  var a = vec3f(0.0);
  var tau = 1e30;
  var node = select(0u, END, n == 0u);
  loop {
    if (node == END) { break; }
    if (node >= leafBase) {
      let q = node - leafBase;
      pairTerm(pi, vi, posB[q], sourceVel(q), q == j, need, &a, &tau);
      node = escapeOf(node, n);
      continue;
    }
    let c = bitcast<vec4f>(nodes[2u * node]);
    let b = nodes[2u * node + 1u];
    let d = c.xyz - pi.xyz;
    let d2 = dot(d, d);
    let size = bitcast<f32>(b.x);
    let off = bitcast<f32>(b.y);
    let crit = size * P.invTheta + off;
    if (d2 > crit * crit) {
      a += pull(pi, c, P.eps2);
      tau = min(tau, nodeStep(pi.w, c.w, d2, reachOf(size, off), need));
      node = b.w;
      continue;
    }
    let range = ranges[node];
    if (range.y - range.x < P.leafSize) {
      for (var q = range.x; q <= range.y; q++) {
        pairTerm(pi, vi, posB[q], sourceVel(q), q == j, need, &a, &tau);
      }
      node = b.w;
      continue;
    }
    node = b.z;
  }
  slotF[4u * k] = vec4f(a, tau);
}
