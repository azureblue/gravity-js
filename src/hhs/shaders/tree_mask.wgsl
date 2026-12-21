// Level 0's tree input with the fast members' masses zeroed (then aggregated
// again): the slow members' pull on the fast ones (tree_slow.wgsl). Every mass
// is set, not only the fast ones zeroed: the input may still hold an earlier
// split's zeros. Also clears the aggregation's flags.
@group(0) @binding(1) var<storage, read> ctl: array<u32>;
@group(0) @binding(2) var<storage, read> slotU: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> posB: array<vec4f>;
@group(0) @binding(4) var<storage, read> velB: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> flags: array<u32>;
@group(0) @binding(6) var<storage, read> slotF: array<vec4f>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x;
  let n = ctl[1];
  if (j + 1u < n) { flags[j] = 0u; }
  if (j >= n) { return; }
  let k = bitcast<u32>(velB[j].w);
  posB[j].w = select(slotF[4u * k + 2u].w, 0.0, slotU[k].y != 0u);
}
