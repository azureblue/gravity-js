// Level 0's fast members (level 1): the pull of the slow ones, from level 0's
// tree with the fast masses zeroed (tree_mask.wgsl). Dispatched over level 1.
#include "params.wgsl"
#include "physics.wgsl"
@group(0) @binding(1) var<storage, read> ctl: array<u32>;
@group(0) @binding(2) var<storage, read> nodes: array<vec4u>;
@group(0) @binding(3) var<storage, read> ranges: array<vec2u>;
@group(0) @binding(4) var<storage, read> posB: array<vec4f>;
@group(0) @binding(5) var<storage, read> slotU: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> slotF: array<vec4f>;
@group(0) @binding(7) var<storage, read> velB: array<vec4f>; // w: the member index (for its radius)
#include "tree.wgsl"

// The softening² of the member (radius ri) with sorted body q (pairEps2).
fn softOf(ri: f32, q: u32) -> f32 {
  return pairEps2(ri, slotF[4u * bitcast<u32>(velB[q].w) + 3u].w);
}

@compute @workgroup_size(256) // dispatched with level 1's args (blocks of 256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = levelZeroCount();
  let off1 = ctl[4];
  let nf = ctl[5];
  let m = gid.x;
  if (m >= nf) { return; }
  let leafBase = n - 1u;
  let k = slotU[off1 + m].z;
  let pi = slotF[4u * k + 2u];
  let ri = slotF[4u * k + 3u].w;
  var a = vec3f(0.0);
  var node = 0u;
  loop {
    if (node == END) { break; }
    if (node >= leafBase) {
      a += pull(pi, posB[node - leafBase], softOf(ri, node - leafBase)); // itself: mass 0
      node = escapeOf(node, n);
      continue;
    }
    let c = bitcast<vec4f>(nodes[2u * node]);
    let b = nodes[2u * node + 1u];
    let d = c.xyz - pi.xyz;
    let crit = bitcast<f32>(b.x) * P.invTheta + bitcast<f32>(b.y);
    if (dot(d, d) > crit * crit) {
      a += pull(pi, c, P.eps2);
      node = b.w;
      continue;
    }
    let range = ranges[node];
    if (range.y - range.x < P.leafSize) {
      for (var q = range.x; q <= range.y; q++) { a += pull(pi, posB[q], softOf(ri, q)); }
      node = b.w;
      continue;
    }
    node = b.z;
  }
  slotF[4u * (off1 + m) + 1u] = vec4f(a, 0.0);
}
