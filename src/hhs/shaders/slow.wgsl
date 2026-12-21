// Level lv.d: the pull of its slow members on its fast ones (dispatched over level
// lv.d + 1, blocks of WG / PARTS). Four threads per fast member, one per partial
// sum, as slowMember (common.wgsl): the same result bit for bit. Sources go
// through workgroup memory a tile at a time.
#include "common.wgsl"

var<workgroup> tileP: array<vec4f, WG>;
var<workgroup> tileSlow: array<u32, WG>;
var<workgroup> tileR: array<f32, WG>; // radii (pairEps2)
var<workgroup> partA: array<vec3f, WG>;
var<workgroup> levelN: u32;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let off = ctl[CTL_LEVELS + 4u * lv.d];
  if (lid.x == 0u) { levelN = ctl[CTL_LEVELS + 4u * lv.d + 1u]; }
  let n = workgroupUniformLoad(&levelN);
  let nf = ctl[CTL_LEVELS + 4u * (lv.d + 1u) + 1u];
  let part = lid.x & (PARTS - 1u);
  let m = wid.x * (WG / PARTS) + lid.x / PARTS;
  let k = slotU[off + n + min(m, max(nf, 1u) - 1u)].z;
  let pi = slotF[4u * (off + k) + 2u];
  let ri = slotF[4u * (off + k) + 3u].w;
  var a = vec3f(0.0);
  for (var t = 0u; t < n; t += WG) {
    let j = t + lid.x;
    if (j < n) {
      tileP[lid.x] = slotF[4u * (off + j) + 2u];
      tileSlow[lid.x] = select(0u, 1u, slotU[off + j].y == 0u);
      tileR[lid.x] = slotF[4u * (off + j) + 3u].w;
    }
    workgroupBarrier();
    let cnt = min(WG, n - t);
    for (var u = part; u < cnt; u += PARTS) {
      if (tileSlow[u] == 0u) { continue; }
      a += pull(pi, tileP[u], pairEps2(ri, tileR[u]));
    }
    workgroupBarrier();
  }
  partA[lid.x] = a;
  workgroupBarrier();
  if (part == 0u && m < nf) {
    let b = lid.x;
    slotF[4u * (off + n + m) + 1u] = vec4f((partA[b] + partA[b + 1u]) + (partA[b + 2u] + partA[b + 3u]), 0.0);
  }
}
