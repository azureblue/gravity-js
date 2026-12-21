// Level lv.d: kick by dt/2; with DRIFT, then drift the slow members by dt.
#include "common.wgsl"

override DRIFT: bool = false;

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let off = ctl[CTL_LEVELS + 4u * lv.d];
  let n = ctl[CTL_LEVELS + 4u * lv.d + 1u];
  if (gid.x < n) { kickMember(off, n, gid.x, lv.d, DRIFT); }
}
