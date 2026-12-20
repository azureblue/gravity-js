// WGSL shader sources.
//
// Data layout (shared by 2D and 3D):
//   pos[i] = vec4(x, y, z, mass)   -- z = 0 in 2D mode
//   vel[i] = vec4(vx, vy, vz, 0)

// All-pairs gravity with workgroup-shared tiles (GPU Gems 3, ch. 31 style),
// generated for a given workgroup size (wg) and bodies per thread (bpt).
//
// The workgroup cooperatively loads tiles of `wg` source bodies into shared
// memory; each invocation accumulates the pull of every tile body on its `bpt`
// bodies. bpt > 1 reuses each shared-memory read for several bodies, which
// helps GPUs that are limited by shared-memory bandwidth (e.g. Intel iGPUs).
//
// Only the first `params.sources` bodies attract anything. In "all pairs"
// mode sources == count; in "heavy only" mode the heavy bodies are stored first
// and sources == number of heavy bodies, so the cost is N * sources.
//
// Integration is symplectic Euler (kick then drift), equivalent to leapfrog.
export function makeComputeWGSL(wg, bpt) {
  const B = [...Array(bpt).keys()];
  const unroll = Math.max(1, 4 / bpt); // keep ~4 independent interactions in flight
  const U = [...Array(unroll).keys()];
  return /* wgsl */ `
struct Params {
  dt: f32,
  G: f32,
  eps2: f32,
  count: u32,
  sources: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> posIn: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> posOut: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> vel: array<vec4f>;

const WG: u32 = ${wg}u;
var<workgroup> tile: array<vec4f, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3u,
        @builtin(local_invocation_id) lid: vec3u) {
  let n = params.count;
  let ns = params.sources;
  let eps2 = params.eps2;
  let base = wid.x * (WG * ${bpt}u) + lid.x;
${B.map((b) => `
  let i${b} = base + ${b * wg}u;
  let p${b} = select(vec4f(0.0), posIn[min(i${b}, n - 1u)], i${b} < n);
  var a${b} = vec3f(0.0);`).join('')}

  for (var t = 0u; t < ns; t += WG) {
    // Slots past the last source get mass 0 and contribute nothing.
    let j = t + lid.x;
    tile[lid.x] = select(vec4f(0.0), posIn[min(j, n - 1u)], j < ns);
    workgroupBarrier();

    // Only loop over the filled part of the tile (rounded up to the unroll).
    let cnt = (min(WG, ns - t) + ${unroll - 1}u) & ~${unroll - 1}u;
    for (var k = 0u; k < cnt; k += ${unroll}u) {
${U.map((u) => `      let q${u} = tile[k + ${u}u];`).join('\n')}
${U.flatMap((u) => B.map((b) => `      { let d = q${u}.xyz - p${b}.xyz; let r = inverseSqrt(dot(d, d) + eps2); a${b} += d * (q${u}.w * r * r * r); }`)).join('\n')}
    }
    workgroupBarrier();
  }

  // Self-interaction contributes exactly 0 because d = 0 and eps2 > 0.
  let kick = params.G * params.dt;
${B.map((b) => `
  if (i${b} < n) {
    let v = vel[i${b}].xyz + a${b} * kick;
    vel[i${b}] = vec4f(v, 0.0);
    posOut[i${b}] = vec4f(p${b}.xyz + v * params.dt, p${b}.w);
  }`).join('')}
}
`;
}

// Instanced camera-facing quads with additive blending into an HDR target.
// viewProj + projScale make this work for both orthographic (2D) and
// perspective (3D) cameras: offsetting clip.xy by r * (P00, P11) is the same
// as offsetting the view-space position by r, i.e. a billboard.
export const particleWGSL = /* wgsl */ `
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
`;

const fullscreenVS = /* wgsl */ `
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

// Used with blend (src: zero, dst: constant) to fade the HDR buffer for trails.
export const fadeWGSL = /* wgsl */ `
${fullscreenVS}
@fragment
fn fs() -> @location(0) vec4f { return vec4f(0.0); }
`;

// HDR -> display: exponential tonemap + gamma.
export const tonemapWGSL = /* wgsl */ `
${fullscreenVS}
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<uniform> exposure: vec4f;

@fragment
fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let c = textureLoad(hdr, vec2i(fc.xy), 0).rgb * exposure.x;
  let m = 1.0 - exp(-c);
  return vec4f(pow(m, vec3f(1.0 / 2.2)), 1.0);
}
`;
