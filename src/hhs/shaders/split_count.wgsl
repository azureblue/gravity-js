// Split of level lv.d, 1 of 3: fast members per block of WG.
#include "common.wgsl"

var<workgroup> partial: array<u32, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let off = ctl[CTL_LEVELS + 4u * lv.d];
  let n = ctl[CTL_LEVELS + 4u * lv.d + 1u];
  let k = wid.x * WG + lid.x;
  partial[lid.x] = select(0u, 1u, k < n && isFast(off, k, lv.d));
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    if (lid.x < s) { partial[lid.x] += partial[lid.x + s]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) { ctl[CTL_BLOCKS + wid.x] = partial[0]; }
}
