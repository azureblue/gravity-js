// Split of level lv.d, 2 of 3 (one workgroup): block offsets (exclusive scan of
// the block sums), the next level's place and size, its dispatch args, stats.
// If the stack is full, the level doesn't split (its members stay together).
#include "common.wgsl"

// Dispatch args over each level's members (x, 1, 1, unused). Bound only here: a
// buffer read by an indirect dispatch may not be writable in that dispatch.
@group(0) @binding(7) var<storage, read_write> args: array<u32>;

var<workgroup> sums: array<u32, WG>;
var<workgroup> carry: u32;
var<workgroup> blocksW: u32;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3u) {
  let d = lv.d;
  let off = ctl[CTL_LEVELS + 4u * d];
  let n = ctl[CTL_LEVELS + 4u * d + 1u];
  if (lid.x == 0u) {
    carry = 0u;
    blocksW = (n + WG - 1u) / WG;
  }
  let blocks = workgroupUniformLoad(&blocksW); // loops with barriers need a uniform bound
  for (var base = 0u; base < blocks; base += WG) {
    let b = base + lid.x;
    let v = select(0u, ctl[CTL_BLOCKS + b], b < blocks);
    sums[lid.x] = v;
    workgroupBarrier();
    for (var s = 1u; s < WG; s <<= 1u) { // inclusive Hillis–Steele scan
      let t = select(0u, sums[lid.x - s], lid.x >= s);
      workgroupBarrier();
      sums[lid.x] += t;
      workgroupBarrier();
    }
    let c = carry;
    if (b < blocks) { ctl[CTL_BLOCKS + b] = c + sums[lid.x] - v; }
    workgroupBarrier();
    if (lid.x == WG - 1u) { carry = c + sums[WG - 1u]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    var total = carry;
    let full = off + n + total > P.cap;
    if (full) {
      total = 0u;
      atomicAdd(&stats[ST_OVERFLOW], 1u);
    }
    atomicAdd(&stats[ST_STEPS + d], 1u);
    ctl[CTL_LEVELS + 4u * d + 2u] = select(0u, 1u, full);
    ctl[CTL_LEVELS + 4u * (d + 1u)] = off + n;
    ctl[CTL_LEVELS + 4u * (d + 1u) + 1u] = total;
    // per depth: blocks of WG members, then blocks of WG / PARTS (forces, slow)
    args[8u * (d + 1u)] = (total + WG - 1u) / WG;
    args[8u * (d + 1u) + 1u] = 1u;
    args[8u * (d + 1u) + 2u] = 1u;
    args[8u * (d + 1u) + 4u] = (total + WG / PARTS - 1u) / (WG / PARTS);
    args[8u * (d + 1u) + 5u] = 1u;
    args[8u * (d + 1u) + 6u] = 1u;
    if (total > 0u) {
      atomicMax(&stats[ST_MAXSET + d + 1u], total);
      atomicMax(&stats[ST_DEEPEST], d + 1u);
      atomicAdd(&stats[ST_FAST], total);
    }
  }
}
