// Radix sort, pass 2: exclusive scan of the digit-major histogram
// (16 * numBlocks entries) in a single workgroup.
#include "params.wgsl"
@group(0) @binding(3) var<storage, read_write> hist: array<u32>;

var<workgroup> s: array<u32, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let m = 16u * params.sortBlocks;
  let per = (m + (WG - 1u)) / WG;
  let start = min(t * per, m);
  let end = min(start + per, m);

  var sum = 0u;
  for (var k = start; k < end; k++) { sum += hist[k]; }
  s[t] = sum;
  workgroupBarrier();
  for (var off = 1u; off < WG; off <<= 1u) {
    var x = s[t];
    if (t >= off) { x += s[t - off]; }
    workgroupBarrier();
    s[t] = x;
    workgroupBarrier();
  }
  var run = s[t] - sum;
  for (var k = start; k < end; k++) {
    let v = hist[k];
    hist[k] = run;
    run += v;
  }
}
