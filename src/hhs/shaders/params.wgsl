// Parameters of a step, shared by every kernel of the integrator.
struct Params {
  G: f32,
  eps2: f32,
  eta: f32,
  budget: f32,     // energy budget (0: off), see hhs_core.hpp
  cap: u32,        // stack slots
  maxDepth: u32,
  q: u32,          // base step dt = q 2^-s
  s: u32,
  dt: f32,         // the same as a float
  topSteps: u32,   // steps of the deep kernel's top level when it starts at depth 0
  topDepth: u32,   // the depth the deep kernel starts at
  invTheta: f32,   // level 0's tree: 1 / opening angle
  leafSize: u32,   // and its leaf buckets
  bodySoft: f32,   // pairs of bodies with radii: softened by bodySoft x the larger radius (0: off)
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<uniform> P: Params;

fn dtAt(d: u32) -> f32 { return ldexp(P.dt, -i32(d)); }

