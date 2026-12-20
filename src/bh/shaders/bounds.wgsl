// bounds[0..2] = max (as f2u), bounds[3..5] = ~min (as ~f2u), so that both use
// atomicMax and a zero-cleared buffer is the identity.
#include "params.wgsl"
#include "float_order.wgsl"
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> bounds: array<atomic<u32>, 8>;

var<workgroup> smin: array<vec3f, WG>;
var<workgroup> smax: array<vec3f, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let p = pos[min(gid.x, params.n - 1u)].xyz; // out-of-range threads repeat a real body
  smin[t] = p;
  smax[t] = p;
  workgroupBarrier();
  for (var s = (WG / 2u); s > 0u; s >>= 1u) {
    if (t < s) {
      smin[t] = min(smin[t], smin[t + s]);
      smax[t] = max(smax[t], smax[t + s]);
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let mn = smin[0];
    let mx = smax[0];
    atomicMax(&bounds[0], f2u(mx.x));
    atomicMax(&bounds[1], f2u(mx.y));
    atomicMax(&bounds[2], f2u(mx.z));
    atomicMax(&bounds[3], ~f2u(mn.x));
    atomicMax(&bounds[4], ~f2u(mn.y));
    atomicMax(&bounds[5], ~f2u(mn.z));
  }
}
