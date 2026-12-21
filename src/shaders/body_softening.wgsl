// Per-body softening for pairs of real bodies, and merging on contact (planets, stars, black holes): such a pair
// is softened by the larger of the two bodies' radii, times k (the "Body softening ×"
// slider), and never less than the page's softening. Every other pair keeps the page's
// softening. Gravity really does weaken inside a body, so two suns passing within a solar
// radius pull like overlapping spheres instead of point masses, and the adaptive step
// stays bounded by the bodies' sizes.
//
// The solvers compute every pair with the page's softening; this pass then corrects the
// few real-real pairs: after a step (kick + drift with this step's dt and kick), each
// real body gets the difference between the two pulls, Δa, with the positions the step
// started from (x - v dt):  v += G Δa kick,  x += G Δa kick dt  (what the step would have
// done with Δa included). Both bodies of a pair are corrected, so momentum is conserved.
//   collect  real bodies (with mass) go to a list: state and index
//   correct  one thread per listed body, against the whole list
//   refresh  merging (params.merge): the list takes the corrected states
//   absorber each listed body finds its absorber, the heaviest real body it
//            overlaps (distance < the sum of their radii, at the step's end) if that one is heavier
//            (equal masses: the lower index)
//   merge    a body nobody absorbs takes in every body whose absorber it is: masses add, position at
//            the center of mass, velocity from momentum; the type is the heavier one's, or the higher
//            type if the masses are within 2× (a planet hitting a star stays a star; anything hitting a
//            black hole becomes a black hole). An absorbed body becomes dead: mass 0, type -1 (not drawn,
//            pulls nothing). A body whose absorber is itself being absorbed waits a step (no mass is lost
//            in pile-ups).
//   reset    empties the list
// Only sources the solver summed directly count (index < sources: "heavy only" all pairs,
// the particle mesh's heavy bodies); others were not pulled by pairs to begin with.

#include "bodies.wgsl"

struct Params {
  eps2: f32,       // the page's softening², the solver's own (Plummer)
  hs: f32,         // > 0: the solver uses the cubic spline with this support instead (TreePM)
  k: f32,          // body softening ×
  G: f32,
  massUnit: f32,   // solar masses per mass unit
  lengthAU: f32,   // AU per length unit
  count: u32,
  sources: u32,
  merge: u32,      // 1: overlapping real bodies merge
  _a: u32,
  _b: u32,
  _c: u32,
};

struct StepClock {
  dt: f32,
  kick: f32,
};

struct Real {
  pos: vec4f,
  vel: vec4f,
  index: u32,
  absorber: i32,   // merging: list position of the body that absorbs this one, -1 none
  _b: u32,
  _c: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> clock: StepClock;
@group(0) @binding(2) var<storage, read_write> pos: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> list: array<Real>;
struct Counters {
  count: atomic<u32>,
  merged: atomic<u32>, // bodies absorbed so far (stats)
};
@group(0) @binding(5) var<storage, read_write> counters: Counters;

@compute @workgroup_size(WG)
fn collect(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.count) { return; }
  let v = vel[i];
  let p = pos[i];
  if (bodyKind(v.w) < PLANET || p.w <= 0.0) { return; }
  let slot = atomicAdd(&counters.count, 1u);
  if (slot < RMAX) { list[slot] = Real(p, v, i, -1, 0u, 0u); }
}

// GADGET-2 cubic-spline softened factor (as in treepm/shaders/short_range.wgsl).
fn splineFactor(r2: f32, hs: f32) -> f32 {
  if (r2 >= hs * hs) {
    let inv = inverseSqrt(r2);
    return inv * inv * inv;
  }
  let u = sqrt(r2) / hs;
  let h3 = hs * hs * hs;
  if (u < 0.5) { return (10.666666667 + u * u * (32.0 * u - 38.4)) / h3; }
  return (21.333333333 - 48.0 * u + 38.4 * u * u - 10.666666667 * u * u * u - 0.066666667 / (u * u * u)) / h3;
}

// radius in simulation units
fn radiusOf(r: Real) -> f32 {
  return bodyRadiusAU(bodyKind(r.vel.w), r.pos.w * params.massUnit) / params.lengthAU;
}

@compute @workgroup_size(64)
fn correct(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  let n = min(atomicLoad(&counters.count), RMAX);
  if (t >= n) { return; }
  let me = list[t];
  let dt = clock.dt;
  let xi = me.pos.xyz - me.vel.xyz * dt; // where the step started
  let ri = params.k * radiusOf(me);
  var acc = vec3f(0.0);
  for (var j = 0u; j < n; j++) {
    if (j == t) { continue; }
    let o = list[j];
    if (o.index >= params.sources) { continue; }
    let e = max(ri, params.k * radiusOf(o));
    let e2 = e * e;
    if (e2 <= params.eps2) { continue; } // the page's softening is the larger: nothing to correct
    let d = (o.pos.xyz - o.vel.xyz * dt) - xi;
    let r2 = dot(d, d);
    let soft = inverseSqrt(r2 + e2);
    var base: f32;
    if (params.hs > 0.0) { base = splineFactor(r2, params.hs); }
    else { let b = inverseSqrt(r2 + params.eps2); base = b * b * b; }
    acc += d * (o.pos.w * (soft * soft * soft - base));
  }
  let dv = acc * (params.G * clock.kick);
  let i = me.index;
  let v = vel[i];
  vel[i] = vec4f(v.xyz + dv, v.w);
  let p = pos[i];
  pos[i] = vec4f(p.xyz + dv * dt, p.w);
}

// The true radius (merging uses the bodies' sizes, not the softening factor).
fn trueRadius(r: Real) -> f32 {
  return bodyRadiusAU(bodyKind(r.vel.w), r.pos.w * params.massUnit) / params.lengthAU;
}

fn heavier(a: Real, b: Real) -> bool {
  return a.pos.w > b.pos.w || (a.pos.w == b.pos.w && a.index < b.index);
}

@compute @workgroup_size(64)
fn refresh(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  let n = min(atomicLoad(&counters.count), RMAX);
  if (t >= n) { return; }
  // the corrected state (correct wrote it to pos/vel)
  let i = list[t].index;
  list[t].pos = pos[i];
  list[t].vel = vel[i];
}

@compute @workgroup_size(64)
fn absorber(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  let n = min(atomicLoad(&counters.count), RMAX);
  if (t >= n) { return; }
  let me = list[t];
  let ri = trueRadius(me);
  var best = -1;
  for (var j = 0u; j < n; j++) {
    if (j == t) { continue; }
    let o = list[j];
    if (!heavier(o, me)) { continue; }
    let d = o.pos.xyz - me.pos.xyz;
    let reach = ri + trueRadius(o);
    if (dot(d, d) >= reach * reach) { continue; }
    if (best < 0 || heavier(o, list[best])) { best = i32(j); }
  }
  list[t].absorber = best;
}

@compute @workgroup_size(64)
fn merge(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  let n = min(atomicLoad(&counters.count), RMAX);
  if (t >= n) { return; }
  let me = list[t];
  if (me.absorber >= 0) {
    // absorbed, unless the absorber is itself being absorbed (then: next step)
    if (list[me.absorber].absorber >= 0) { return; }
    pos[me.index] = vec4f(me.pos.xyz, 0.0);
    vel[me.index] = vec4f(0.0, 0.0, 0.0, -1.0);
    atomicAdd(&counters.merged, 1u);
    return;
  }
  var m = me.pos.w;
  var mx = me.pos.xyz * m;
  var mv = me.vel.xyz * m;
  var kind = bodyKind(me.vel.w);
  var heaviest = me.pos.w; // the type decides by the masses at the time of the hit
  var any = false;
  for (var j = 0u; j < n; j++) {
    let o = list[j];
    if (o.absorber != i32(t)) { continue; }
    any = true;
    let mo = o.pos.w;
    m += mo;
    mx += o.pos.xyz * mo;
    mv += o.vel.xyz * mo;
    let ko = bodyKind(o.vel.w);
    if (ko > kind && mo * 2.0 >= heaviest) { kind = ko; } // within 2×: the higher type
  }
  if (!any) { return; }
  pos[me.index] = vec4f(mx / m, m);
  vel[me.index] = vec4f(mv / m, f32(kind));
}

@compute @workgroup_size(1)
fn reset() {
  atomicStore(&counters.count, 0u);
}
