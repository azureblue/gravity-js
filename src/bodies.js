// Physical sizes of bodies (the JavaScript twin of shaders/bodies.wgsl): masses in solar
// masses, radii in AU. Body type: vel.w (0 particle, 1 debris, 2 planet, 3 star, 4 black hole).

const EARTH_MASS = 3.0035e-6;
const EARTH_RADIUS = 4.2635e-5; // AU
const SUN_RADIUS = 4.6505e-3; // AU

export const REAL = 2; // types from here on (planets, stars, black holes) have a size

export function bodyKind(w) {
  return Math.round(Math.min(Math.max(w, 0), 4));
}

// Radius in AU of a planet, star or black hole (its drawn accretion ring); 0 otherwise.
export function bodyRadiusAU(kind, mSun) {
  switch (kind) {
    case 2: {
      const e = mSun / EARTH_MASS;
      return EARTH_RADIUS * (e <= 2 ? e ** 0.28 : 1.214 * (Math.min(e, 130) / 2) ** 0.55);
    }
    case 3:
      return SUN_RADIUS * (mSun < 1 ? mSun ** 0.8 : mSun ** 0.57);
    case 4:
      return 3 * SUN_RADIUS * Math.cbrt(mSun);
    default:
      return 0;
  }
}
