// Adaptive global time step (src/stepcontrol.js). Every body takes the same step;
// it is set each step from the current state, as η times the shortest time scale
// of the pairs that matter:
//
//   a pair's time scale: the shorter of its free-fall time sqrt(r^3 / G(mi + mj)) / √2
//   and its fly-by time r / |vi - vj| (relaxed for weak fly-bys, as in hhs_core.hpp);
//   r is softened, so a softened pass is never resolved more finely than softening allows.
//
//   which pairs matter: pairs of real bodies (planets, stars, black holes: type >= 2)
//   always do. Pairs with a particle or debris (dust, a galaxy's stars) are held to an
//   energy budget instead: a pass with step η τ changes the energy by about
//   G mi mj / r · η², so such a pair gets a larger η, up to sqrt(budget r / (mi mj)),
//   while that stays within the budget (energyAcc · M² / R). Dust thereby doesn't
//   shorten the step (not even around a galaxy's core); a planet thrown at a star does,
//   and so do two suns passing.
//
// A pair with dust has a step of at least budget^(3/4) r^(9/4) / (√(2G) m²), m the
// heavier mass (the free-fall time, and the fly-by time with its relaxation, are both at
// least sqrt(η r³ / G msum) for η <= 1/2), and r >= ε (softened). So only pairs with a
// real body or a body of m >= heavyMass = sqrt(budget^(3/4) ε^(9/4) / (√(2G) dtMax)) / 2
// can need a step below dtMax: they are found as every body against a short list of
// those (the heavy list).
// Per step, in one compute pass:
//   collect  real bodies and bodies with m >= heavyMass go to the list (with velocities)
//   pairs    every body against the list: the shortest pair step (atomic min)
//   plan     dt = clamp(that, dtMin, dtMax), growing at most `growth`× per step;
//            kick = (previous dt + dt) / 2 (leapfrog with a varying step)
//   (the solver's kick + drift reads dt and kick from the clock)
//   finish   time += dt
// Without the adaptive step only plan and finish run (dt = dtMax).
//
// The sim time is kept as a float pair (hi + lo, ~48 bits): a step can be 10^-6 of it.

#include "bodies.wgsl"

const REAL: f32 = 2.0; // vel.w (type) of planets, stars and black holes
const INF_BITS: u32 = 0x7f7fffffu; // the largest f32: "none" (WGSL has no infinity)

struct Clock {
  dt: f32,          // this step (the solvers read dt and kick)
  kick: f32,        // this step's velocity kick: (previous dt + dt) / 2
  timeHi: f32,
  timeLo: f32,
  dtPrev: f32,
  steps: u32,
  minStep: atomic<u32>,    // shortest pair step of this step (f32 bits)
  heavyCount: atomic<u32>, // bodies on the heavy list
  lastMin: f32,     // stats: the last step's shortest pair step (the largest f32: none)
  lastHeavy: u32,   // stats: the last step's heavy list length
  _a: u32,
  _b: u32,
  // written by the page (stepcontrol.js, configure)
  dtMax: f32,
  dtMin: f32,
  eta: f32,
  budget: f32,      // energyAcc · M² / R (0: every pair uses η)
  bodySoft: f32,    // body softening × (body_softening.wgsl): pairs of real bodies are softened by their radii
  heavyMass: f32,   // the heavy list's threshold (see the top)
  G: f32,
  eps2: f32,
  count: u32,
  adaptive: u32,
  growth: f32,
  _c: u32,
  massUnit: f32,    // solar masses per mass unit
  lengthAU: f32,    // AU per length unit
  _d: u32,
  _e: u32,
};

struct Heavy {
  pos: vec4f,
  vel: vec4f,
};

@group(0) @binding(0) var<storage, read_write> clock: Clock;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> vel: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> heavy: array<Heavy>;

@compute @workgroup_size(WG)
fn collect(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= clock.count) { return; }
  let p = pos[i];
  let v = vel[i];
  if (p.w <= 0.0 || (p.w < clock.heavyMass && v.w < REAL)) { return; }
  let slot = atomicAdd(&clock.heavyCount, 1u);
  if (slot < HMAX) { heavy[slot] = Heavy(p, v); }
}

// The pair's step: η τ (see the top). real: both are planets, stars or black holes.
fn pairStep(d: vec3f, dv: vec3f, mprod: f32, msum: f32, r2: f32, real: bool) -> f32 {
  let r = sqrt(r2);
  var eta = clock.eta;
  if (!real && clock.budget > 0.0) { eta = max(eta, sqrt(clock.budget * r / mprod)); }
  let mu = clock.G * msum;
  var tau = 3.0e38;
  if (mu > 0.0) { tau = sqrt(r2 * r / mu) * 0.70710678; }
  let dv2 = dot(dv, dv);
  if (dv2 > 0.0) {
    var fb = r * inverseSqrt(dv2);
    // Weak fly-bys (x = r dv² / G msum > 1/η) deflect by less than η even unresolved.
    if (mu > 0.0) {
      let xe = r * dv2 / mu * eta;
      if (xe > 1.0) { fb *= sqrt(xe); }
    }
    tau = min(tau, fb);
  }
  return eta * tau;
}

var<workgroup> wgMin: atomic<u32>;

@compute @workgroup_size(WG)
fn pairs(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  if (lid.x == 0u) { atomicStore(&wgMin, INF_BITS); }
  workgroupBarrier();
  var best = bitcast<f32>(INF_BITS);
  let i = gid.x;
  if (i < clock.count) {
    let p = pos[i];
    let mi = p.w;
    if (mi > 0.0) {
      let vi = vel[i];
      let v = vi.xyz;
      let nh = min(atomicLoad(&clock.heavyCount), HMAX);
      for (var j = 0u; j < nh; j++) {
        let h = heavy[j];
        let d = h.pos.xyz - p.xyz;
        let d2 = dot(d, d);
        let real = vi.w >= REAL && h.vel.w >= REAL;
        var eps2 = clock.eps2;
        if (real && clock.bodySoft > 0.0) {
          // a pair of real bodies is softened by the larger radius (body_softening.wgsl)
          let e = clock.bodySoft * max(bodyRadiusAU(bodyKind(vi.w), mi * clock.massUnit),
                                       bodyRadiusAU(bodyKind(h.vel.w), h.pos.w * clock.massUnit)) / clock.lengthAU;
          eps2 = max(eps2, e * e);
        }
        let r2 = d2 + eps2;
        if (d2 > 0.0) { // d2 = 0: itself
          best = min(best, pairStep(d, h.vel.xyz - v, mi * h.pos.w, mi + h.pos.w, r2, real));
        }
      }
    }
  }
  if (best < bitcast<f32>(INF_BITS)) { atomicMin(&wgMin, bitcast<u32>(best)); }
  workgroupBarrier();
  if (lid.x == 0u) {
    let m = atomicLoad(&wgMin);
    if (m != INF_BITS) { atomicMin(&clock.minStep, m); }
  }
}

@compute @workgroup_size(1)
fn plan() {
  let found = bitcast<f32>(atomicExchange(&clock.minStep, INF_BITS));
  clock.lastMin = found;
  clock.lastHeavy = atomicExchange(&clock.heavyCount, 0u);
  var dt = clock.dtMax;
  if (clock.adaptive != 0u) {
    dt = clamp(min(found, clock.growth * clock.dtPrev), clock.dtMin, clock.dtMax);
  }
  clock.dt = dt;
  clock.kick = 0.5 * (clock.dtPrev + dt);
}

@compute @workgroup_size(1)
fn finish() {
  // time += dt, as a float pair (two-sum, then renormalized)
  let a = clock.timeHi;
  let b = clock.dt;
  let s = a + b;
  let bb = s - a;
  let err = (a - (s - bb)) + (b - bb);
  let lo = clock.timeLo + err;
  let t = s + lo;
  clock.timeLo = lo - (t - s);
  clock.timeHi = t;
  clock.dtPrev = clock.dt;
  clock.steps += 1u;
}
