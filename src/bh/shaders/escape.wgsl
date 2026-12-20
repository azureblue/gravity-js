// Ropes for stackless traversal: the escape of a node is where to continue
// after it is done (accepted, or its subtree finished): the right sibling of the
// nearest ancestor-or-self that is a left child; END past the root.
// One thread per node, internal and leaf (2n - 1 in total). Stored in the node
// buffer (see escapeOf), so traversal kernels need no extra binding.
#include "params.wgsl"
@group(0) @binding(1) var<storage, read> children: array<vec2u>;
@group(0) @binding(2) var<storage, read> parent: array<u32>;
@group(0) @binding(4) var<storage, read_write> nodeWords: array<u32>; // the nodes buffer, as u32

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let u = gid.x;
  let leafBase = params.n - 1u;
  if (u >= 2u * params.n - 1u) { return; }
  var cur = u;
  var esc = END;
  // Root is node 0 (internal), or leaf 0 when n == 1 (also index 0).
  for (var guard = 0u; guard < 128u && cur != 0u; guard++) {
    let par = parent[cur];
    let ch = children[par];
    if (ch.x == cur) {
      esc = ch.y;
      break;
    }
    cur = par;
  }
  if (u < leafBase) {
    // Internal: replaces .w of the record (the right child, which is escape(left)).
    nodeWords[(2u * u + 1u) * 4u + 3u] = esc;
  } else {
    nodeWords[2u * leafBase * 4u + (u - leafBase)] = esc;
  }
}
