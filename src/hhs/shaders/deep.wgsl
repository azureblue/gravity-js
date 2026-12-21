// The rest of the recursion in one workgroup: level P.topDepth (already in the
// control buffer) and every level below it, as evolve() in hhs.hpp, with an
// explicit stack instead of recursion. The deep levels hold few bodies (their
// sets shrink several times per level), so one workgroup is enough, and the
// whole recursion takes one dispatch instead of a few per level step.
#include "common.wgsl"

var<workgroup> scan: array<u32, WG>;
var<workgroup> uni: u32;       // a value made uniform by workgroupUniformLoad
var<workgroup> base: u32;

fn barrier() {
  storageBarrier();
  workgroupBarrier();
}

// Every member of the level: relative positions, then forces and pair steps.
fn forces(off: u32, n: u32, d: u32, lid: u32) {
  for (var k = lid; k < n; k += WG) { gatherMember(off, k); }
  barrier();
  for (var k = lid; k < n; k += WG) { forceMember(off, n, k, d); }
  barrier();
}

// Splits level d into fast and slow members (member order kept); returns the
// fast count (uniform).
fn split(off: u32, n: u32, d: u32, lid: u32) -> u32 {
  // pass 1: count, to know whether the stack has room
  var mine = 0u;
  for (var k = lid; k < n; k += WG) { mine += select(0u, 1u, isFast(off, k, d)); }
  scan[lid] = mine;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    if (lid < s) { scan[lid] += scan[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    var total = scan[0];
    if (off + n + total > P.cap) {
      total = 0u;
      atomicAdd(&stats[ST_OVERFLOW], 1u);
    }
    uni = total;
    base = 0u;
  }
  let total = workgroupUniformLoad(&uni);
  // pass 2: flags and the next level, a block of WG members at a time
  let chunks = (n + WG - 1u) / WG; // n is uniform (from workgroupUniformLoad in the caller)
  for (var c = 0u; c < chunks; c++) {
    let k = c * WG + lid;
    let fast = k < n && total > 0u && isFast(off, k, d);
    let f = select(0u, 1u, fast);
    scan[lid] = f;
    workgroupBarrier();
    for (var s = 1u; s < WG; s <<= 1u) {
      let t = select(0u, scan[lid - s], lid >= s);
      workgroupBarrier();
      scan[lid] += t;
      workgroupBarrier();
    }
    let b = base;
    if (k < n) {
      let pos = b + scan[lid] - f;
      slotU[off + k].y = select(0u, pos + 1u, fast);
      if (fast) { slotU[off + n + pos] = vec4u(slotU[off + k].x, 0u, k, 0u); }
    }
    workgroupBarrier();
    if (lid == WG - 1u) { base = b + scan[WG - 1u]; }
    workgroupBarrier();
  }
  barrier();
  if (lid == 0u) {
    atomicAdd(&stats[ST_STEPS + d], 1u);
    ctl[CTL_LEVELS + 4u * d + 2u] = 0u;
    ctl[CTL_LEVELS + 4u * (d + 1u)] = off + n;
    ctl[CTL_LEVELS + 4u * (d + 1u) + 1u] = total;
    if (total > 0u) {
      atomicMax(&stats[ST_MAXSET + d + 1u], total);
      atomicMax(&stats[ST_DEEPEST], d + 1u);
      atomicAdd(&stats[ST_FAST], total);
    }
  }
  return total;
}

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lidv: vec3u) {
  let lid = lidv.x;
  let top = P.topDepth;
  var offs: array<u32, MAXD>;
  var ns: array<u32, MAXD>;
  var step: array<u32, MAXD>;
  if (lid == 0u) {
    uni = ctl[CTL_LEVELS + 4u * top + 1u];
    base = ctl[CTL_LEVELS + 4u * top];
  }
  ns[top] = workgroupUniformLoad(&uni);
  offs[top] = workgroupUniformLoad(&base);
  if (ns[top] == 0u) { return; }
  let topSteps = select(2u, P.topSteps, top == 0u);

  var d = top;
  var enter = true;
  var post = false; // after the level below returned: the second half of a step
  loop {
    let off = offs[d];
    let n = ns[d];
    if (enter) {
      enter = false;
      forces(off, n, d, lid);
      step[d] = 0u;
    }
    if (post) {
      post = false;
      forces(off, n, d, lid);
      let nf = ns[d + 1u];
      for (var m = lid; m < nf; m += WG) { slowMember(off, n, m); }
      barrier();
      for (var k = lid; k < n; k += WG) { kickMember(off, n, k, d, false); }
      barrier();
      step[d] += 1u;
    }
    if (step[d] == select(2u, topSteps, d == top)) {
      if (d == top) { break; }
      d -= 1u;
      post = true;
      continue;
    }
    let nf = split(off, n, d, lid);
    ns[d + 1u] = nf;
    offs[d + 1u] = off + n;
    for (var m = lid; m < nf; m += WG) { slowMember(off, n, m); }
    barrier();
    for (var k = lid; k < n; k += WG) { kickMember(off, n, k, d, true); }
    barrier();
    if (nf > 0u) {
      d += 1u;
      enter = true;
    } else {
      post = true;
    }
  }
}
