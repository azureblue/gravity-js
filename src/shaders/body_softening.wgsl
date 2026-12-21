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
  merge: u32,      // 1: overlapping real bodies merge (and debris and particles, below)
  debrisScale: f32, // debris collision radius: this × its radius at rock density
  contact: f32,    // debris touches at this share of its collision radius (flat simulations merge too easily)
  hashSize: u32,   // cells of the debris hash grid (a power of 2)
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
  radius: f32,     // its true radius (simulation units), for accretion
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
  maxR: atomic<u32>,   // the largest debris radius this step (f32 bits): the hash grid's cells are CELL × this
  merges: atomic<u32>, // entries in mergeList
  deep: atomic<u32>,   // 1: some debris has z != 0 (the search then covers 27 cells, else the 9 of its plane)
  _a: u32,
  _b: u32,
  _c: u32,
};
@group(0) @binding(5) var<storage, read_write> counters: Counters;
@group(0) @binding(6) var<storage, read_write> heads: array<atomic<i32>>; // hash grid: the first debris body per cell
// per body i: links[2i] the next debris body in its cell (later: as an absorber, its first merge
// list entry), links[2i + 1] its absorber (-1: none)
@group(0) @binding(7) var<storage, read_write> links: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read_write> mergeList: array<vec2u>;   // (victim, absorber)
// find's own views of the grid and the links (plain loads: atomic loads skip the cache on some
// GPUs). WGSL allows two variables per binding if no entry point uses both; find has its own
// bind group layout, with binding 6 read-only.
@group(0) @binding(6) var<storage, read> headsR: array<i32>;
@group(0) @binding(7) var<storage, read_write> linksR: array<i32>;

@compute @workgroup_size(WG)
fn collect(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.count) { return; }
  let v = vel[i];
  let p = pos[i];
  if (bodyKind(v.w) < PLANET || p.w <= 0.0) { return; }
  let slot = atomicAdd(&counters.count, 1u);
  if (slot < RMAX) {
    list[slot] = Real(p, v, i, -1, bodyRadiusAU(bodyKind(v.w), p.w * params.massUnit) / params.lengthAU, 0u);
  }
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

// ---------- Debris and particles (params.merge) ----------
// Accretion: a particle or debris body inside a real body (closer than the real body's radius
// plus its own) is absorbed by it (the heaviest such). Coagulation: debris touching heavier
// debris (the sum of their radii) is absorbed by the heaviest it touches. A debris body's
// radius is debrisScale × its radius at rock density (a debris body stands for a swarm of
// rocks: its collision size is a choice, not physics). Particles (a galaxy's stars, gas)
// never coagulate. Merges follow the same rules as real bodies' (mass, momentum, center of
// mass; a body whose absorber is itself absorbed waits a step). Merged debris stays debris,
// however heavy: a planetesimal keeps its collision size (the renderer draws debris at that
// size, and from 10× the typical mass on more and more like a planet).
//   maxRadius  the largest debris radius (the grid's cell size), absorberOf = -1
//   clearHeads empties the hash grid
//   insert     debris goes into its cell's list
//   find       each particle and debris body: its absorber
//   prepare    each body: no merge list entry yet
//   append     victims whose absorber isn't absorbed itself go to mergeList (and the absorber notes its first entry)
//   apply      one thread per absorber (its first list entry) merges all its victims

const ROCK_AU: f32 = 3.617e-3; // radius in AU of a body of 1 solar mass at rock density (3000 kg/m³)
const MERGE_MAX: u32 = 4096u;  // merges per step (more: the rest wait a step)
const CELL: f32 = 4.0;         // hash grid cells: this × the largest debris radius
const CHAIN: u32 = 64u;        // bodies looked at per cell (find)

fn debrisRadius(p: vec4f) -> f32 {
  return params.debrisScale * ROCK_AU * pow(max(p.w * params.massUnit, 0.0), 1.0 / 3.0) / params.lengthAU;
}

fn cellOf(x: vec3f, cs: f32) -> vec3i {
  return vec3i(floor(x / cs));
}

fn hashOf(c: vec3i) -> u32 {
  return ((u32(c.x) * 73856093u) ^ (u32(c.y) * 19349663u) ^ (u32(c.z) * 83492791u)) & (params.hashSize - 1u);
}

fn heavierBody(a: u32, b: u32) -> bool {
  let ma = pos[a].w;
  let mb = pos[b].w;
  return ma > mb || (ma == mb && a < b);
}

var<workgroup> wgMaxR: atomic<u32>;

// (a workgroup's maximum first: one global atomic per workgroup, not per body)
@compute @workgroup_size(WG)
fn maxRadius(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  if (lid.x == 0u) { atomicStore(&wgMaxR, 0u); }
  workgroupBarrier();
  let i = gid.x;
  if (i < params.count) {
    atomicStore(&links[2u * i + 1u], -1);
    let p = pos[i];
    if (bodyKind(vel[i].w) == DEBRIS && p.w > 0.0) {
      atomicMax(&wgMaxR, bitcast<u32>(debrisRadius(p)));
      if (p.z != 0.0) { atomicStore(&counters.deep, 1u); } // rare: 3D bodies
    }
  }
  workgroupBarrier();
  if (lid.x == 0u) {
    let m = atomicLoad(&wgMaxR);
    if (m > 0u) { atomicMax(&counters.maxR, m); }
  }
}

// After find: links[2i] (the cell lists are no longer needed) becomes "no merge list entry yet".
@compute @workgroup_size(WG)
fn prepare(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < params.count) { atomicStore(&links[2u * gid.x], 0x7fffffff); }
}

@compute @workgroup_size(WG)
fn clearHeads(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < params.hashSize) { atomicStore(&heads[gid.x], -1); }
}

@compute @workgroup_size(WG)
fn insert(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.count) { return; }
  let p = pos[i];
  let maxR = bitcast<f32>(atomicLoad(&counters.maxR));
  if (bodyKind(vel[i].w) != DEBRIS || p.w <= 0.0 || maxR <= 0.0) { return; }
  atomicStore(&links[2u * i], atomicExchange(&heads[hashOf(cellOf(p.xyz, CELL * maxR))], i32(i)));
}

@compute @workgroup_size(WG)
fn find(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.count) { return; }
  let p = pos[i];
  let w = vel[i].w;
  let kind = bodyKind(w);
  if (w < -0.5 || p.w <= 0.0 || kind > DEBRIS) { return; }
  let ri = select(0.0, params.contact * debrisRadius(p), kind == DEBRIS);
  var best = -1;
  // accretion: the heaviest real body it is inside
  let nr = min(atomicLoad(&counters.count), RMAX);
  for (var j = 0u; j < nr; j++) {
    let o = list[j].index;
    let q = pos[o];
    if (q.w <= 0.0) { continue; } // merged away this step
    let reach = list[j].radius + ri; // (before this step's merges among real bodies: close enough)
    let d = q.xyz - p.xyz;
    if (dot(d, d) >= reach * reach) { continue; }
    if (best < 0 || heavierBody(o, u32(best))) { best = i32(o); }
  }
  // coagulation: the heaviest heavier debris it touches, from the neighboring cells
  let maxR = bitcast<f32>(atomicLoad(&counters.maxR));
  if (best < 0 && kind == DEBRIS && maxR > 0.0) {
    // cells are CELL × the largest radius: every partner (within ri + maxR <= 2 maxR) is in a
    // cell overlapping the body's search box, 2 (or 1) cells per axis
    let cs = CELL * maxR;
    let reach = ri + maxR;
    let lo = cellOf(p.xyz - vec3f(reach), cs);
    let hi = cellOf(p.xyz + vec3f(reach), cs);
    let deep = atomicLoad(&counters.deep) != 0u;
    let zlo = select(cellOf(p.xyz, cs).z, lo.z, deep);
    let zhi = select(cellOf(p.xyz, cs).z, hi.z, deep);
    for (var cz = zlo; cz <= zhi; cz++) {
      for (var cy = lo.y; cy <= hi.y; cy++) {
        for (var cx = lo.x; cx <= hi.x; cx++) {
          var j = headsR[hashOf(vec3i(cx, cy, cz))];
          var guard = 0u;
          loop {
            // at most CHAIN bodies per cell: with huge collision sizes (Debris size × far up) all debris
            // falls into a few cells and this would be N² (a GPU hang); contacts beyond wait a step or two
            if (j < 0 || guard >= CHAIN) { break; }
            guard++;
            let ju = u32(j);
            if (ju != i && heavierBody(ju, i)) {
              let q = pos[ju];
              let reach = ri + params.contact * debrisRadius(q);
              let d = q.xyz - p.xyz;
              if (dot(d, d) < reach * reach && (best < 0 || heavierBody(ju, u32(best)))) { best = j; }
            }
            j = linksR[2u * ju];
          }
        }
      }
    }
  }
  linksR[2u * i + 1u] = best;
}

@compute @workgroup_size(WG)
fn append(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.count) { return; }
  let a = atomicLoad(&links[2u * i + 1u]);
  if (a < 0) { return; }
  if (atomicLoad(&links[2u * u32(a) + 1u]) >= 0 || pos[u32(a)].w <= 0.0) { return; } // its absorber is absorbed itself: next step
  let slot = atomicAdd(&counters.merges, 1u);
  if (slot < MERGE_MAX) {
    mergeList[slot] = vec2u(i, u32(a));
    atomicMin(&links[2u * u32(a)], i32(slot)); // the absorber's first entry (apply)
  }
}

@compute @workgroup_size(64)
fn apply(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  let n = min(atomicLoad(&counters.merges), MERGE_MAX);
  if (t >= n) { return; }
  let a = mergeList[t].y;
  if (atomicLoad(&links[2u * a]) != i32(t)) { return; } // the absorber's first entry does it
  let pa = pos[a];
  let va = vel[a];
  var m = pa.w;
  var mx = pa.xyz * pa.w;
  var mv = va.xyz * pa.w;
  var kind = bodyKind(va.w);
  for (var s = t; s < n; s++) {
    let e = mergeList[s];
    if (e.y != a) { continue; }
    let v = e.x;
    let pv = pos[v];
    let vv = vel[v];
    m += pv.w;
    mx += pv.xyz * pv.w;
    mv += vv.xyz * pv.w;
    let kv = bodyKind(vv.w);
    if (kv > kind && pv.w * 2.0 >= pa.w) { kind = kv; }
    pos[v] = vec4f(pv.xyz, 0.0);
    vel[v] = vec4f(0.0, 0.0, 0.0, -1.0);
    atomicAdd(&counters.merged, 1u);
  }
  pos[a] = vec4f(mx / m, m);
  vel[a] = vec4f(mv / m, f32(kind));
}

@compute @workgroup_size(1)
fn reset() {
  atomicStore(&counters.count, 0u);
  atomicStore(&counters.maxR, 0u);
  atomicStore(&counters.merges, 0u);
  atomicStore(&counters.deep, 0u);
}
