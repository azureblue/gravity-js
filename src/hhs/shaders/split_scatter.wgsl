// Split of level lv.d, 3 of 3: each member's fast flag; fast members are copied,
// in member order, into the next level.
#include "common.wgsl"

var<workgroup> scan: array<u32, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let off = ctl[CTL_LEVELS + 4u * lv.d];
  let n = ctl[CTL_LEVELS + 4u * lv.d + 1u];
  let full = ctl[CTL_LEVELS + 4u * lv.d + 2u] != 0u;
  let k = wid.x * WG + lid.x;
  let fast = k < n && !full && isFast(off, k, lv.d);
  let f = select(0u, 1u, fast);
  scan[lid.x] = f;
  workgroupBarrier();
  for (var s = 1u; s < WG; s <<= 1u) {
    let t = select(0u, scan[lid.x - s], lid.x >= s);
    workgroupBarrier();
    scan[lid.x] += t;
    workgroupBarrier();
  }
  if (k < n) {
    let pos = ctl[CTL_BLOCKS + wid.x] + scan[lid.x] - f;
    slotU[off + k].y = select(0u, pos + 1u, fast);
    if (fast) { slotU[off + n + pos] = vec4u(slotU[off + k].x, 0u, k, 0u); }
  }
}
