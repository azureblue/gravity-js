// Karras 2012, "Maximizing Parallelism in the Construction of BVHs, Octrees,
// and k-d Trees". Duplicate keys are disambiguated by index.
#include "params.wgsl"
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> children: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> parent: array<u32>;
@group(0) @binding(4) var<storage, read_write> ranges: array<vec2u>;

fn delta(i: i32, j: i32) -> i32 {
  if (j < 0 || j >= i32(params.n)) { return -1; }
  let a = keys[i];
  let b = keys[j];
  if (a == b) { return 32 + i32(countLeadingZeros(u32(i) ^ u32(j))); }
  return i32(countLeadingZeros(a ^ b));
}

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = i32(params.n);
  let i = i32(gid.x);
  if (i >= n - 1) { return; }

  // Direction of the range and its far end.
  let d = select(-1, 1, delta(i, i + 1) > delta(i, i - 1));
  let dmin = delta(i, i - d);
  var lmax = 2;
  while (delta(i, i + lmax * d) > dmin) { lmax *= 2; }
  var l = 0;
  for (var t = lmax / 2; t >= 1; t /= 2) {
    if (delta(i, i + (l + t) * d) > dmin) { l += t; }
  }
  let j = i + l * d;

  // Split position.
  let dnode = delta(i, j);
  var s = 0;
  var t = l;
  loop {
    t = (t + 1) / 2;
    if (delta(i, i + (s + t) * d) > dnode) { s += t; }
    if (t <= 1) { break; }
  }
  let gamma = i + s * d + min(d, 0);

  let leafBase = u32(n - 1);
  let left = select(u32(gamma), leafBase + u32(gamma), min(i, j) == gamma);
  let right = select(u32(gamma + 1), leafBase + u32(gamma + 1), max(i, j) == gamma + 1);
  children[i] = vec2u(left, right);
  ranges[i] = vec2u(u32(min(i, j)), u32(max(i, j))); // sorted bodies covered by node i
  parent[left] = u32(i);
  parent[right] = u32(i);
}
