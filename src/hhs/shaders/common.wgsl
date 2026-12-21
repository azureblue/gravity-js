// The hierarchical integrator on the GPU (see src/integrator/hhs.hpp for the
// scheme and src/hhs/simulation.js for the schedule): bindings shared by every
// kernel, the pair time step and the per-member operations of a level.
//
// Levels live on one stack of slots: level d's members are slots
// [offset, offset + count); its fast set, level d + 1, starts right after it.
// Per slot:
//   slotU: (body index, fast flag = position in level d + 1 plus 1 or 0, the
//           member index in level d - 1 it came from, unused)
//   slotF: 4 vec4 per slot: (acceleration, shortest pair step), the pull of the
//           parent level's slow members (for a fast member), and the member
//           relative to the level's first one: (position, mass), (velocity, 0)
// Forces are float, relative to the level's first member, as the CPU's
// float-force build; the state is 64-bit fixed point (fixed.wgsl).
#include "fixed.wgsl"
#include "params.wgsl"
#include "physics.wgsl"

const WG: u32 = 256u;
const MAXD: u32 = 64u;           // levels the control buffer has room for
const CTL_LEVELS: u32 = 0u;      // per depth: offset, count, no split (stack full), unused
const CTL_BLOCKS: u32 = 256u;    // block sums of the split in progress
// stats (atomics): per depth the largest set and the level steps; then totals
const ST_MAXSET: u32 = 0u;
const ST_STEPS: u32 = 64u;
const ST_DEEPEST: u32 = 128u;
const ST_FAST: u32 = 129u;
const ST_OVERFLOW: u32 = 130u;

struct Level {
  d: u32,
  _a: u32,
  _b: u32,
  _c: u32,
};

struct Body {
  pHi: vec4i,
  pLo: vec4u,
  vHi: vec4i,
  vLo: vec4u,
};

@group(0) @binding(1) var<uniform> lv: Level;
@group(0) @binding(2) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(3) var<storage, read_write> slotU: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> slotF: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> ctl: array<u32>;
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>>;

fn posOf(i: u32) -> Fix { return Fix(bodies[i].pHi.xyz, bodies[i].pLo.xyz); }
fn velOf(i: u32) -> Fix { return Fix(bodies[i].vHi.xyz, bodies[i].vLo.xyz); }
fn massOf(i: u32) -> f32 { return bitcast<f32>(bodies[i].pHi.w); }
fn radiusOf(i: u32) -> f32 { return bitcast<f32>(bodies[i].vHi.w); } // planets, stars, black holes; 0: the rest

// Member k of the level at `off`: its position and velocity relative to the
// level's first member, its mass and its radius (pairEps2).
fn gatherMember(off: u32, k: u32) {
  let i = slotU[off + k].x;
  let o = slotU[off].x;
  let p = toF(fixSub(posOf(i), posOf(o)));
  let v = toF(fixSub(velOf(i), velOf(o)));
  slotF[4u * (off + k) + 2u] = vec4f(p, massOf(i));
  slotF[4u * (off + k) + 3u] = vec4f(v, radiusOf(i));
}

// The pull of the level's other members on member k and its shortest pair step
// (exact where it is below the level's dt). Direct sums as PARTS partial sums,
// part p over members j = p, p + 4, ... in order, combined as (0 + 1) + (2 + 3):
// the top levels' kernels give each part its own thread (forces.wgsl), the
// deep kernel one thread all four, with the same result bit for bit.
const PARTS: u32 = 4u;

fn forceMember(off: u32, n: u32, k: u32, d: u32) {
  let pi = slotF[4u * (off + k) + 2u];
  let vi = slotF[4u * (off + k) + 3u];
  let need = dtAt(d);
  var a0 = vec3f(0.0);
  var a1 = vec3f(0.0);
  var a2 = vec3f(0.0);
  var a3 = vec3f(0.0);
  var tau = 1e30;
  for (var j = 0u; j < n; j += 4u) {
    pairTerm(pi, vi, slotF[4u * (off + j) + 2u], slotF[4u * (off + j) + 3u], j == k, need, &a0, &tau);
    if (j + 1u < n) { pairTerm(pi, vi, slotF[4u * (off + j + 1u) + 2u], slotF[4u * (off + j + 1u) + 3u], j + 1u == k, need, &a1, &tau); }
    if (j + 2u < n) { pairTerm(pi, vi, slotF[4u * (off + j + 2u) + 2u], slotF[4u * (off + j + 2u) + 3u], j + 2u == k, need, &a2, &tau); }
    if (j + 3u < n) { pairTerm(pi, vi, slotF[4u * (off + j + 3u) + 2u], slotF[4u * (off + j + 3u) + 3u], j + 3u == k, need, &a3, &tau); }
  }
  slotF[4u * (off + k)] = vec4f((a0 + a1) + (a2 + a3), tau);
}

// Fast member m (slot off + n + m of the next level): the pull of the level's
// slow members only. Their mutual forces belong to the level below.
fn slowMember(off: u32, n: u32, m: u32) {
  let k = slotU[off + n + m].z;
  let pi = slotF[4u * (off + k) + 2u];
  let ri = slotF[4u * (off + k) + 3u].w;
  var a = array<vec3f, 4>(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0)); // the partial sums, as in forceMember
  for (var j = 0u; j < n; j++) {
    if (slotU[off + j].y != 0u) { continue; }
    a[j & 3u] += pull(pi, slotF[4u * (off + j) + 2u], pairEps2(ri, slotF[4u * (off + j) + 3u].w));
  }
  slotF[4u * (off + n + m) + 1u] = vec4f((a[0] + a[1]) + (a[2] + a[3]), 0.0);
}

// Whether member k is fast at depth d: some pair step within the level is shorter than its dt.
fn isFast(off: u32, k: u32, d: u32) -> bool {
  return d < P.maxDepth && slotF[4u * (off + k)].w < dtAt(d);
}

// Kick by dt/2 (slow members: the whole level's pull, fast ones: the slow
// members' only), then, if `drift`, drift the slow members by dt.
fn kickMember(off: u32, n: u32, k: u32, d: u32, drift: bool) {
  let s = slotU[off + k];
  let i = s.x;
  var a: vec3f;
  if (s.y > 0u) {
    a = slotF[4u * (off + n + s.y - 1u) + 1u].xyz;
  } else {
    a = slotF[4u * (off + k)].xyz;
  }
  let v = fixAdd(velOf(i), fromF(a * ldexp(P.dt, -i32(d) - 1)));
  bodies[i].vHi = vec4i(v.h, bodies[i].vHi.w); // w: the radius
  bodies[i].vLo = vec4u(v.l, 0u);
  if (drift && s.y == 0u) {
    let x = fixAdd(posOf(i), mulShift(v, P.q, P.s + d));
    bodies[i].pHi = vec4i(x.h, bodies[i].pHi.w);
    bodies[i].pLo = vec4u(x.l, 0u);
  }
}
