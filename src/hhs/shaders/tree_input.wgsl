// Level 0's members (gathered: relative to the first one) as the tree build's
// input: positions with masses, velocities with the member index in w.
@group(0) @binding(1) var<storage, read> ctl: array<u32>;
@group(0) @binding(2) var<storage, read> slotF: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> posA: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> velA: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> bounds: array<u32, 8>;
@group(0) @binding(6) var<storage, read_write> flags: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  let n = ctl[1];
  if (k < 8u) { bounds[k] = 0u; } // the build's scratch, cleared here to stay in one pass
  if (k + 1u < n) { flags[k] = 0u; }
  if (k >= n) { return; }
  posA[k] = slotF[4u * k + 2u];
  velA[k] = vec4f(slotF[4u * k + 3u].xyz, bitcast<f32>(k));
}
