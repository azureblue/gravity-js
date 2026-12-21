// Physical sizes of bodies, shared by the renderer (particles.wgsl) and the per-body
// softening (body_softening.wgsl); src/bodies.js is the JavaScript twin. Masses in solar
// masses, radii in AU. Body type: vel.w (0 particle, 1 debris, 2 planet, 3 star, 4 black hole).

const PARTICLE: u32 = 0u;
const DEBRIS: u32 = 1u;
const PLANET: u32 = 2u;
const STAR: u32 = 3u;
const HOLE: u32 = 4u;

const EARTH_MASS: f32 = 3.0035e-6;
const EARTH_RADIUS: f32 = 4.2635e-5; // AU
const SUN_RADIUS: f32 = 4.6505e-3;   // AU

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

// Radius in AU of a planet, star or black hole (its drawn accretion ring: the event
// horizon is far smaller); 0 for particles and debris.
fn bodyRadiusAU(kind: u32, mSun: f32) -> f32 {
  switch kind {
    case PLANET: { return EARTH_RADIUS * planetRadius(mSun / EARTH_MASS); }
    case STAR: { return SUN_RADIUS * starRadius(mSun); }
    case HOLE: { return 3.0 * SUN_RADIUS * pow(mSun, 1.0 / 3.0); }
    default: { return 0.0; }
  }
}

fn bodyKind(w: f32) -> u32 {
  return u32(clamp(w, 0.0, 4.0) + 0.5);
}
