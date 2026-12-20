// Bottom-up: one thread per leaf climbs towards the root. At each node the
// first arriving thread stops; the second (both children done) computes the
// node. Child data is exchanged through atomics so it is coherent across
// workgroups. The traversal-friendly node record is written to `nodes`:
//   nodes[2i]   = (com.xyz, mass)                     as bits
//   nodes[2i+1] = (size, |com - box center|, left, escape)  (.w is set by the escape pass;
//                 the right child is escape[left])
#include "params.wgsl"
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> children: array<vec2u>;
@group(0) @binding(3) var<storage, read> parent: array<u32>;
@group(0) @binding(4) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> nodeData: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> nodes: array<vec4u>;

const S: u32 = NODE_ATOMIC_STRIDE;

struct Agg { com: vec3f, mass: f32, mn: vec3f, mx: vec3f };

fn load(c: u32) -> Agg {
  let leafBase = params.n - 1u;
  if (c >= leafBase) {
    let p = pos[c - leafBase];
    return Agg(p.xyz, p.w, p.xyz, p.xyz);
  }
  let o = c * S;
  var a: Agg;
  a.com = vec3f(bitcast<f32>(atomicLoad(&nodeData[o])), bitcast<f32>(atomicLoad(&nodeData[o + 1u])), bitcast<f32>(atomicLoad(&nodeData[o + 2u])));
  a.mass = bitcast<f32>(atomicLoad(&nodeData[o + 3u]));
  a.mn = vec3f(bitcast<f32>(atomicLoad(&nodeData[o + 4u])), bitcast<f32>(atomicLoad(&nodeData[o + 5u])), bitcast<f32>(atomicLoad(&nodeData[o + 6u])));
  a.mx = vec3f(bitcast<f32>(atomicLoad(&nodeData[o + 7u])), bitcast<f32>(atomicLoad(&nodeData[o + 8u])), bitcast<f32>(atomicLoad(&nodeData[o + 9u])));
  return a;
}

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = params.n;
  let k = gid.x;
  if (k >= n || n < 2u) { return; }

  var node = parent[n - 1u + k];
  for (var guard = 0u; guard < 128u; guard++) {
    if (atomicAdd(&flags[node], 1u) == 0u) { return; } // sibling not done yet

    let ch = children[node];
    let a = load(ch.x);
    let b = load(ch.y);
    let m = a.mass + b.mass;
    let com = select((a.com + b.com) * 0.5, (a.com * a.mass + b.com * b.mass) / m, m > 0.0);
    let mn = min(a.mn, b.mn);
    let mx = max(a.mx, b.mx);

    let o = node * S;
    atomicStore(&nodeData[o], bitcast<u32>(com.x));
    atomicStore(&nodeData[o + 1u], bitcast<u32>(com.y));
    atomicStore(&nodeData[o + 2u], bitcast<u32>(com.z));
    atomicStore(&nodeData[o + 3u], bitcast<u32>(m));
    atomicStore(&nodeData[o + 4u], bitcast<u32>(mn.x));
    atomicStore(&nodeData[o + 5u], bitcast<u32>(mn.y));
    atomicStore(&nodeData[o + 6u], bitcast<u32>(mn.z));
    atomicStore(&nodeData[o + 7u], bitcast<u32>(mx.x));
    atomicStore(&nodeData[o + 8u], bitcast<u32>(mx.y));
    atomicStore(&nodeData[o + 9u], bitcast<u32>(mx.z));

    let ext = mx - mn;
    let size = max(max(ext.x, ext.y), ext.z);
    let off = length(com - (mn + mx) * 0.5);
    nodes[2u * node] = vec4u(bitcast<vec3u>(com), bitcast<u32>(m));
    nodes[2u * node + 1u] = vec4u(bitcast<u32>(size), bitcast<u32>(off), ch.x, ch.y);

    if (node == 0u) { return; }
    node = parent[node];
  }
}
