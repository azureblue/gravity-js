// HDR -> display: exponential tonemap + gamma.
#include "fullscreen.wgsl"

@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<uniform> exposure: vec4f;

@fragment
fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let c = textureLoad(hdr, vec2i(fc.xy), 0).rgb * exposure.x;
  let m = 1.0 - exp(-c);
  return vec4f(pow(m, vec3f(1.0 / 2.2)), 1.0);
}
