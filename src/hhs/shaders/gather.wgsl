// Level lv.d: members relative to the first one (then forces.wgsl).
#include "common.wgsl"

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let off = ctl[CTL_LEVELS + 4u * lv.d];
  let n = ctl[CTL_LEVELS + 4u * lv.d + 1u];
  if (gid.x < n) { gatherMember(off, gid.x); }
}
