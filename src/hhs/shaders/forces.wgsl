// Level lv.d: every member's acceleration and shortest pair step (direct sums).
// Four threads per member, one per partial sum (forceMember in common.wgsl: the
// same terms in the same order, so the same result bit for bit); sources go
// through workgroup memory a tile at a time. Dispatched with the level's
// args for blocks of WG / PARTS members.
#include "common.wgsl"

var<workgroup> tileP: array<vec4f, WG>;
var<workgroup> tileV: array<vec4f, WG>;
var<workgroup> partA: array<vec3f, WG>;
var<workgroup> partT: array<f32, WG>;
var<workgroup> levelN: u32;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let off = ctl[CTL_LEVELS + 4u * lv.d];
  if (lid.x == 0u) { levelN = ctl[CTL_LEVELS + 4u * lv.d + 1u]; }
  let n = workgroupUniformLoad(&levelN);
  let part = lid.x & (PARTS - 1u);
  let k = wid.x * (WG / PARTS) + lid.x / PARTS;
  let kk = min(k, n - 1u);
  let pi = slotF[4u * (off + kk) + 2u];
  let vi = slotF[4u * (off + kk) + 3u].xyz;
  let need = dtAt(lv.d);
  var a = vec3f(0.0);
  var tau = 1e30;
  for (var t = 0u; t < n; t += WG) {
    let j = t + lid.x;
    if (j < n) {
      tileP[lid.x] = slotF[4u * (off + j) + 2u];
      tileV[lid.x] = slotF[4u * (off + j) + 3u];
    }
    workgroupBarrier();
    let cnt = min(WG, n - t);
    for (var u = part; u < cnt; u += PARTS) {
      pairTerm(pi, vi, tileP[u], tileV[u].xyz, t + u == k, need, &a, &tau);
    }
    workgroupBarrier();
  }
  partA[lid.x] = a;
  partT[lid.x] = tau;
  workgroupBarrier();
  if (part == 0u && k < n) {
    let b = lid.x;
    let sum = (partA[b] + partA[b + 1u]) + (partA[b + 2u] + partA[b + 3u]);
    let t = min(min(partT[b], partT[b + 1u]), min(partT[b + 2u], partT[b + 3u]));
    slotF[4u * (off + k)] = vec4f(sum, t);
  }
}
