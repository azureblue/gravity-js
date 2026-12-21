// Bodies: instanced camera-facing quads, additive blending into an HDR target.
// viewProj + projScale make this work for both orthographic (2D) and
// perspective (3D) cameras: offsetting clip.xy by r * (P00, P11) is the same
// as offsetting the view-space position by r, i.e. a billboard.
//
// Body layout (all pages): pos[i] = (x, y, z, mass), vel[i] = (vx, vy, vz, type).
// The type only affects drawing:
//   0 particle    dot colored by speed (heavy ones drawn as a glow)
//   1 debris      small dim speck
//   2 planet      disk; radius from a piecewise fit through the solar system's
//                 planets (rocky R ∝ M^0.28, Neptune-like ∝ M^0.55, gas giants
//                 ~constant ~12 Earth radii); rocky / ice giant / gas giant colors
//   3 star        disk + glow; main-sequence radius ∝ m^0.8 (m < 1) or m^0.57;
//                 color by temperature (∝ m^0.5): red dwarfs to blue giants
//   4 black hole  bright accretion ring around a dark center
// Physical radii come from masses in solar masses and are in AU, converted from and to the
// scenario's units (massUnit, lengthUnit), and scaled by sizeScale.
// Bodies smaller than a few pixels are drawn at a minimum size ∝ radius^(1/3),
// the same rule for every type, so the on-screen order always follows the
// physical size (the Sun > Jupiter > Earth), just compressed.
struct Camera {
  viewProj: mat4x4f,
  projScale: vec2f,   // (P[0][0], P[1][1])
  viewport: vec2f,    // pixels
  radius: f32,        // world-space radius of plain particles
  minPixels: f32,     // minimum on-screen radius in pixels
  brightness: f32,
  speedScale: f32,    // speed that maps to the top of the palette
  massRef: f32,       // typical particle mass
  sizeScale: f32,     // exaggeration of physical radii (1 = true scale)
  massUnit: f32,      // solar masses per mass unit (the scenario's units, src/units.js)
  lengthUnit: f32,    // AU per length unit
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> vel: array<vec4f>;

const PARTICLE: u32 = 0u;
const DEBRIS: u32 = 1u;
const PLANET: u32 = 2u;
const STAR: u32 = 3u;
const HOLE: u32 = 4u;

const EARTH_MASS: f32 = 3.0035e-6;
const EARTH_RADIUS: f32 = 4.2635e-5; // AU
const SUN_RADIUS: f32 = 4.6505e-3;   // AU

struct VSOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,      // 1 = body radius (the quad may extend further for glows)
  @location(1) color: vec3f,
  @location(2) @interpolate(flat) kind: u32,
};

fn palette(t: f32) -> vec3f {
  let slow = vec3f(0.25, 0.45, 1.0);
  let mid  = vec3f(0.85, 0.80, 1.0);
  let fast = vec3f(1.0, 0.62, 0.28);
  return select(mix(mid, fast, t * 2.0 - 1.0), mix(slow, mid, t * 2.0), t < 0.5);
}

fn hash(i: u32) -> f32 {
  var x = i * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  return f32((x >> 22u) ^ x) / 4294967295.0;
}

// Rocky (< ~3 Earth masses), ice giants (Uranus/Neptune-like), gas giants; a
// little per-body variation.
fn planetColor(m: f32, id: u32) -> vec3f {
  let v = hash(id) * 0.25 - 0.125;
  let earths = m / EARTH_MASS;
  if (earths < 3.0) { return vec3f(0.62 + v, 0.6, 0.62 - v); }
  if (earths < 50.0) { return vec3f(0.45, 0.72 + v, 0.95); }
  return vec3f(0.92, 0.76 + v, 0.55 - v);
}

// Planet radius in Earth radii from its mass in Earth masses (fit through the
// solar system: Mars 0.53 vs 0.53 real, Neptune 3.95 vs 3.86, Saturn 10.1 vs
// 9.45, Jupiter 12 vs 11.2; heavier gas giants stay about Jupiter-sized).
fn planetRadius(earths: f32) -> f32 {
  if (earths <= 2.0) { return pow(earths, 0.28); }
  return 1.214 * pow(min(earths, 130.0) / 2.0, 0.55);
}

// Main-sequence radius in solar radii from mass in solar masses.
fn starRadius(m: f32) -> f32 {
  return select(pow(m, 0.57), pow(m, 0.8), m < 1.0);
}

// Minimum on-screen radius for a body of physical radius r (AU): grows as
// r^(1/3), the same for every type, so the drawn order matches the real one.
fn minRadiusPx(r: f32) -> f32 {
  return cam.minPixels * 1.6 * clamp(pow(r / EARTH_RADIUS, 1.0 / 3.0), 0.5, 8.0);
}

// Main-sequence temperature T ≈ 5800 K · m^0.5, mapped to an approximate
// blackbody color: ~3000 K orange-red, 5800 K yellow-white, ~10000 K+ blue-white.
fn starColor(m: f32) -> vec3f {
  let t = clamp(0.5 * log2(max(m, 1e-6)) / 2.0 + 0.5, 0.0, 1.0); // 0: 0.06 Msun, 0.5: 1 Msun, 1: 16 Msun
  let red = vec3f(1.0, 0.45, 0.2);
  let sun = vec3f(1.0, 0.92, 0.78);
  let blue = vec3f(0.62, 0.74, 1.0);
  return select(mix(sun, blue, t * 2.0 - 1.0), mix(red, sun, t * 2.0), t < 0.5);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
  let corner = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
  let p = pos[ii];
  let v4 = vel[ii];
  let kind = u32(clamp(v4.w, 0.0, 4.0) + 0.5);
  let m = max(p.w, 1e-30);
  let mSun = m * cam.massUnit; // for the physical radii and colors
  let toWorld = cam.sizeScale / cam.lengthUnit; // AU -> world units, exaggerated

  var worldR = cam.radius;        // physical (scaled) radius
  var minPx = cam.minPixels;      // smallest on-screen radius
  var extent = 1.0;               // quad size relative to the body radius (glows)
  var color: vec3f;
  switch kind {
    case DEBRIS: {
      worldR = 0.0;
      minPx = cam.minPixels * 0.7;
      color = vec3f(0.62, 0.55, 0.48) * (0.6 * cam.brightness);
    }
    case PLANET: {
      let r = EARTH_RADIUS * planetRadius(mSun / EARTH_MASS);
      worldR = r * toWorld;
      minPx = minRadiusPx(r);
      color = planetColor(mSun, ii) * 1.4;
    }
    case STAR: {
      let r = SUN_RADIUS * starRadius(mSun);
      worldR = r * toWorld;
      minPx = minRadiusPx(r);
      extent = 3.0;
      color = starColor(mSun) * 1.6; // not brighter: the tonemap would wash the temperature color out to white
    }
    case HOLE: {
      // The event horizon is far below a pixel; draw an accretion ring instead.
      let r = 3.0 * SUN_RADIUS * pow(mSun, 1.0 / 3.0);
      worldR = r * toWorld;
      minPx = minRadiusPx(r);
      extent = HOLE_EXTENT;
      color = vec3f(1.0, 0.55, 0.22) * 2.5;
    }
    default: {
      // Plain particle: speed color; heavy ones as a white glow.
      let massRatio = max(m / cam.massRef, 1e-6);
      let sizeF = clamp(pow(massRatio, 1.0 / 3.0), 1.0, 5.0);
      worldR = cam.radius * sizeF;
      minPx = cam.minPixels * sizeF;
      let t = clamp(length(v4.xyz) / cam.speedScale, 0.0, 1.0);
      color = select(palette(t) * cam.brightness, vec3f(3.0, 2.6, 2.0), massRatio > 50.0);
    }
  }

  var clip = cam.viewProj * vec4f(p.xyz, 1.0);
  let r = max(worldR * cam.projScale, (minPx * 2.0 / cam.viewport) * clip.w);
  clip = vec4f(clip.xy + corner * r * extent, clip.zw);

  var out: VSOut;
  out.clip = clip;
  out.uv = corner * extent;
  out.color = color;
  out.kind = kind;
  return out;
}

const HOLE_EXTENT: f32 = 2.2; // the black hole's quad, in ring radii

@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
  let r2 = dot(in.uv, in.uv);
  let r = sqrt(r2);
  var c: vec3f;
  switch in.kind {
    case PLANET: {
      // Solid disk with limb darkening and a soft edge.
      let edge = 1.0 - smoothstep(0.85, 1.0, r);
      let limb = 0.55 + 0.45 * sqrt(saturate(1.0 - r2));
      c = in.color * (edge * limb);
    }
    case STAR: {
      // Bright disk plus a glow out to 3 radii.
      let core = 1.0 - smoothstep(0.8, 1.0, r);
      let glow = exp(-1.6 * r2) * saturate(1.0 - r / 3.0);
      c = in.color * (core + 0.35 * glow);
    }
    case HOLE: {
      // Ring peaking at 0.9 radii; nothing inside (dark against the background). The halo
      // fades to exactly 0 before the quad's edge: the tonemap makes even a faint cut visible
      // as a square.
      let ring = exp(-pow((r - 0.9) / 0.14, 2.0));
      let halo = 0.25 * exp(-pow((r - 1.0) / 0.35, 2.0)) * (1.0 - smoothstep(1.3, HOLE_EXTENT, r));
      c = in.color * (ring + halo) * step(0.55, r);
    }
    default: {
      let a = saturate(1.0 - r2);
      c = in.color * (a * a * a);
    }
  }
  return vec4f(c, 1.0);
}
