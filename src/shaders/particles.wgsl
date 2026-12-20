// Particles: instanced camera-facing quads, additive blending into an HDR target.
// viewProj + projScale make this work for both orthographic (2D) and
// perspective (3D) cameras: offsetting clip.xy by r * (P00, P11) is the same
// as offsetting the view-space position by r, i.e. a billboard.
//
// Body layout (all pages): pos[i] = (x, y, z, mass), vel[i] = (vx, vy, vz, w).
struct Camera {
  viewProj: mat4x4f,
  projScale: vec2f,   // (P[0][0], P[1][1])
  viewport: vec2f,    // pixels
  radius: f32,        // world-space particle radius
  minPixels: f32,     // minimum on-screen radius in pixels
  brightness: f32,
  speedScale: f32,    // speed that maps to the top of the palette
  massRef: f32,       // typical particle mass
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> vel: array<vec4f>;

struct VSOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) color: vec3f,
};

fn palette(t: f32) -> vec3f {
  let slow = vec3f(0.25, 0.45, 1.0);
  let mid  = vec3f(0.85, 0.80, 1.0);
  let fast = vec3f(1.0, 0.62, 0.28);
  return select(mix(mid, fast, t * 2.0 - 1.0), mix(slow, mid, t * 2.0), t < 0.5);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
  let corner = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
  let p = pos[ii];
  let v = vel[ii].xyz;

  let massRatio = max(p.w / cam.massRef, 1e-6);
  let heavy = massRatio > 50.0;
  let sizeF = clamp(pow(massRatio, 1.0 / 3.0), 1.0, 5.0);

  var clip = cam.viewProj * vec4f(p.xyz, 1.0);
  let offWorld = cam.radius * sizeF * cam.projScale;
  let offPix = (cam.minPixels * sizeF * 2.0 / cam.viewport) * clip.w;
  clip = vec4f(clip.xy + corner * max(offWorld, offPix), clip.zw);

  var out: VSOut;
  out.clip = clip;
  out.uv = corner;
  let t = clamp(length(v) / cam.speedScale, 0.0, 1.0);
  out.color = select(palette(t) * cam.brightness, vec3f(3.0, 2.6, 2.0), heavy);
  return out;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
  let a = saturate(1.0 - dot(in.uv, in.uv));
  return vec4f(in.color * (a * a * a), 1.0);
}
