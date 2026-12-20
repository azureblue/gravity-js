// Requires `params` (params.wgsl) and `nodes: array<vec4u>` to be declared first.
// Escape ("rope") of any node. Internal nodes keep it in their record's .w;
// leaf escapes are stored after the 2(n-1) internal records, 4 per vec4u.
fn escapeOf(node: u32) -> u32 {
  let leafBase = params.n - 1u;
  if (node >= leafBase) {
    let k = node - leafBase;
    return nodes[2u * leafBase + (k >> 2u)][k & 3u];
  }
  return nodes[2u * node + 1u].w;
}
