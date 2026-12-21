// The state as floats for drawing: positions (x, y, z, mass) and velocities
// (vx, vy, vz, w: the body type, left as it is).
#include "fixed.wgsl"

struct Body {
  pHi: vec4i,
  pLo: vec4u,
  vHi: vec4i,
  vLo: vec4u,
};

struct Count {
  n: u32,
  _a: u32,
  _b: u32,
  _c: u32,
};

@group(0) @binding(0) var<uniform> count: Count;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> drawPos: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> drawVel: array<vec4f>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= count.n) { return; }
  let b = bodies[i];
  drawPos[i] = vec4f(toF(Fix(b.pHi.xyz, b.pLo.xyz)), bitcast<f32>(b.pHi.w));
  drawVel[i] = vec4f(toF(Fix(b.vHi.xyz, b.vLo.xyz)), drawVel[i].w);
}
