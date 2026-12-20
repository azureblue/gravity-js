#include "params.wgsl"
#include "float_order.wgsl"
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> bounds: array<u32, 8>;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;
@group(0) @binding(4) var<storage, read_write> vals: array<u32>;

fn spread16(x: u32) -> u32 {
  var v = x & 0xffffu;
  v = (v | (v << 8u)) & 0x00ff00ffu;
  v = (v | (v << 4u)) & 0x0f0f0f0fu;
  v = (v | (v << 2u)) & 0x33333333u;
  v = (v | (v << 1u)) & 0x55555555u;
  return v;
}

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.n) { return; }
  let mx = vec2f(u2f(bounds[0]), u2f(bounds[1]));
  let mn = vec2f(u2f(~bounds[3]), u2f(~bounds[4]));
  // Square domain so Morton cells are square.
  let size = max(max(mx.x - mn.x, mx.y - mn.y), 1e-20) * 1.0001;
  let q = clamp((pos[i].xy - mn) / size * 65536.0, vec2f(0.0), vec2f(65535.0));
  keys[i] = spread16(u32(q.x)) | (spread16(u32(q.y)) << 1u);
  vals[i] = i;
}
