// Radix sort, pass 3: scatter to global position = digit/block offset + local rank.
#include "params.wgsl"
struct Pass { shift: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(1) var<uniform> pass_: Pass;
@group(0) @binding(2) var<storage, read> keysIn: array<u32>;
@group(0) @binding(3) var<storage, read> hist: array<u32>;
@group(0) @binding(4) var<storage, read> rank: array<u32>;
@group(0) @binding(5) var<storage, read> valsIn: array<u32>;
@group(0) @binding(6) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(7) var<storage, read_write> valsOut: array<u32>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  for (var e = 0u; e < SORT_KPT; e++) {
    // Strided so neighbouring threads touch neighbouring keys.
    let i = wid.x * SORT_BLOCK + e * WG + lid.x;
    if (i < params.n) {
      let key = keysIn[i];
      let digit = (key >> pass_.shift) & 15u;
      let dst = hist[digit * params.sortBlocks + wid.x] + rank[i];
      keysOut[dst] = key;
      valsOut[dst] = valsIn[i];
    }
  }
}
