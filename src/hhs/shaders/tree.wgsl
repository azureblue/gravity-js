// Level 0's tree: the Barnes–Hut build of src/bh (Morton sort, Karras radix tree,
// bottom-up aggregation, ropes) over level 0's members relative to the first one
// (tree_input.wgsl). Node records (src/bh/shaders/aggregate.wgsl):
//   nodes[2i] = (center of mass, mass), nodes[2i + 1] = (size, |com - box center|, left child, escape)
// then the leaves' escapes, 4 per vec4u. Leaf k (sorted body k) is node n - 1 + k.
// Needs params.wgsl, and `nodes` and `ctl` declared.
const END: u32 = 0xffffffffu; // rope terminator

fn levelZeroCount() -> u32 { return ctl[1]; }

fn escapeOf(node: u32, n: u32) -> u32 {
  let leafBase = n - 1u;
  if (node >= leafBase) {
    let k = node - leafBase;
    return nodes[2u * leafBase + (k >> 2u)][k & 3u];
  }
  return nodes[2u * node + 1u].w;
}

// Largest distance from a node's center of mass to any of its bodies: within
// |com - box center| + half the box diagonal (z extent 0 in 2D; sqrt(3)/2 covers 3D).
fn reachOf(size: f32, off: f32) -> f32 { return off + 0.8660254 * size; }

// The pair step (free fall) of a body of mass mi with an accepted node of mass
// M at distance d2 (squared, to its center of mass): at the nearest any of the
// node's bodies can be, as in src/integrator/tree.hpp. Only steps below `need`
// matter (1e30 otherwise); tested squared first, which most nodes fail.
fn nodeStep(mi: f32, M: f32, d2: f32, reach: f32, need: f32) -> f32 {
  if (M <= 0.0) { return 1e30; }
  let dmin = sqrt(d2) - reach;
  if (dmin <= 0.0) { return 1e30; }
  let r2 = dmin * dmin + P.eps2;
  let r = sqrt(r2);
  let mp = mi * M;
  let eta2 = min(P.eta * P.eta, select(1e30, P.budget * r / mp, P.budget > 0.0 && mp > 0.0));
  let t2 = eta2 * r2 * r / (2.0 * P.G * (mi + M)); // the step squared
  if (t2 >= need * need) { return 1e30; }
  return sqrt(t2);
}
