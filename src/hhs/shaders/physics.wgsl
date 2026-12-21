// The pair time step and the pull of one body on another (needs params.wgsl).

// The softening² of a pair with radii ri and rj (planets, stars, black holes; 0 for the
// rest): eps2, or (bodySoft x the larger radius)² if both have a size and that is
// larger (hhs_core.hpp, pairEps2).
fn pairEps2(ri: f32, rj: f32) -> f32 {
  let e = P.bodySoft * max(ri, rj);
  return select(P.eps2, e * e, ri > 0.0 && rj > 0.0 && e * e > P.eps2);
}

// Pair time step (hhs_core.hpp, pairStepBranchless): the shorter of the free-fall
// and the (relaxed) fly-by time, eta capped by the energy budget, symmetrized.
fn pairStep(d: vec3f, dv: vec3f, msum: f32, mprod: f32, eps2: f32) -> f32 {
  let big = 1e30;
  let r2 = dot(d, d) + eps2;
  let r = sqrt(r2);
  let mu = P.G * msum;
  let massive = mu > 0.0;
  let muSafe = select(1.0, mu, massive);
  let vdotr2 = dot(dv, d) / r2;
  let dv2 = dot(dv, dv);
  let moving = dv2 > 0.0;
  let dv2Safe = select(1.0, dv2, moving);
  let capArg = P.budget * r / select(1.0, mprod, mprod > 0.0);
  let capped = P.budget > 0.0 && mprod > 0.0 && capArg < P.eta * P.eta;
  let eta = select(P.eta, sqrt(capArg), capped);
  let detaRate = select(0.0, vdotr2 * 0.5, capped);
  let tff = select(big, eta * sqrt(r2 * r / muSafe) * 0.7071067811865476, massive);
  let dff = select(0.0, (1.5 * vdotr2 + detaRate) * tff, massive);
  var fb = eta * r / sqrt(dv2Safe);
  let xe = select(big, r * dv2 / muSafe, massive) * eta;
  fb = select(fb, fb * sqrt(xe), xe > 1.0);
  let dfb = fb * (vdotr2 * (1.0 + select(0.0, mu / (dv2Safe * r), massive)) + detaRate);
  let useFb = moving && fb < tff;
  let tau = select(tff, fb, useFb);
  let dtau = clamp(select(select(0.0, dff, massive), dfb, useFb), -1.0, 1.0);
  return tau / (1.0 - dtau * 0.5);
}

// Whether a pair's step could be below `need`, from bounds that need no square
// root: the free-fall time with the pair's eta, eta_e^2 r^3 / (2 mu), and the
// fly-by time, never below eta_e r / |dv|; the symmetrization shortens a step by
// at most 1.5x. Most pairs (light particles far apart) fail it and skip the
// exact step, which only ever changes steps that are >= need anyway (so the
// split, and the result, are the same).
fn mayBeFast(r2: f32, r: f32, dv2: f32, msum: f32, mprod: f32, need: f32) -> bool {
  let cap2 = select(1e30, P.budget * r / mprod, P.budget > 0.0 && mprod > 0.0);
  let eta2 = min(P.eta * P.eta, cap2);
  let need2 = 2.25 * need * need;
  return eta2 * r2 * r < 2.0 * need2 * P.G * msum || eta2 * r2 < need2 * dv2;
}

// The pull of source j on a member at (pi, vi), added to a, and the pair's step
// (if it may be below need) to tau. One function for every kernel, so results
// don't depend on which kernel ran a level. vi.w, vj.w: the bodies' radii (pairEps2).
fn pairTerm(pi: vec4f, vi: vec4f, pj: vec4f, vj: vec4f, isSelf: bool, need: f32, a: ptr<function, vec3f>, tau: ptr<function, f32>) {
  let d = pj.xyz - pi.xyz;
  let e2 = pairEps2(vi.w, vj.w);
  let r2 = dot(d, d) + e2;
  let inv = select(0.0, inverseSqrt(r2), r2 > 0.0); // self with eps = 0: no force
  let r = r2 * inv;
  *a += d * (P.G * pj.w * inv * inv * inv);
  let dv = vj.xyz - vi.xyz;
  if (!isSelf && mayBeFast(r2, r, dot(dv, dv), pi.w + pj.w, pi.w * pj.w, need)) {
    *tau = min(*tau, pairStep(d, dv, pi.w + pj.w, pi.w * pj.w, e2));
  }
}

// The pull of a source (pj: position, mass) on a member at pi, with softening² e2
// (P.eps2 for tree nodes; pairEps2 of the two radii for bodies).
fn pull(pi: vec4f, pj: vec4f, e2: f32) -> vec3f {
  let d = pj.xyz - pi.xyz;
  let r2 = dot(d, d) + e2;
  let inv = select(0.0, inverseSqrt(r2), r2 > 0.0);
  return d * (P.G * pj.w * inv * inv * inv);
}
