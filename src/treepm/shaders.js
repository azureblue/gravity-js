// TreePM short-range force + integration (2D, reuses the Barnes–Hut tree and
// the particle-mesh grid).
//
// Gravity is split at scale rs (Bagla 2002; Springel 2005, GADGET-2), u = r / 2rs:
//   long range : grid, Green = -erf(u) / r (smooth, unsoftened), CIC-deconvolved (src/pm, rs > 0)
//   short range: tree, softened force minus the long-range part
// Softening is GADGET's cubic spline: exactly Newtonian beyond its support
// (2.8 x the Plummer-equivalent eps), so with support <= rcut = 5 rs the sum is
// the softened force everywhere. The tree walk skips every node whose bodies
// are all farther than rcut. The smooth long-range factor is tabulated in r^2
// (built in simulation.js); the steep softened 1/r^3 part is computed exactly.

import { FORCE_WG, END } from '../bh/shaders.js';

export const TABLE = 1024; // short-range factor samples

export const treePmForceWGSL = /* wgsl */ `
const TABLE: u32 = ${TABLE}u;
struct Params {           // the Barnes–Hut params buffer
  n: u32,
  numBlocks: u32,
  dt: f32,
  G: f32,
  eps2: f32,
  invTheta: f32,
  leafSize: u32,
  sortBlocks: u32,
};
struct Split {
  origin: vec2f,          // PM grid corner
  invH: f32,
  grid: u32,              // PM cells per side
  inv2rs: f32,            // 1 / (2 rs)
  rcut2: f32,             // rcut^2
  rcut: f32,
  totalMass: f32,
  center: vec2f,          // PM box center (bodies outside the grid)
  tableScale: f32,        // (TABLE - 1) / rcut^2
  hs: f32,                // spline softening support (2.8 x Plummer-equivalent eps)
  table: array<vec4f, ${TABLE / 4}>, // long-range factor L(r) at r^2 = i / tableScale, 4 per vec4
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> posIn: array<vec4f>;
@group(0) @binding(2) var<storage, read> velIn: array<vec4f>;
@group(0) @binding(3) var<storage, read> nodes: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> posOut: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> velOut: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> counter: array<atomic<u32>, 4>;
@group(0) @binding(7) var<storage, read> ranges: array<vec2u>;
@group(0) @binding(8) var<uniform> split: Split;
@group(0) @binding(9) var<storage, read> forceGrid: array<vec2f>; // long-range acceleration (includes G)

// Escape of any node (see src/bh/shaders.js): internal in .w, leaves after the records.
fn escapeOf(node: u32) -> u32 {
  let leafBase = params.n - 1u;
  if (node >= leafBase) {
    let k = node - leafBase;
    return nodes[2u * leafBase + (k >> 2u)][k & 3u];
  }
  return nodes[2u * node + 1u].w;
}

var<workgroup> wgCount: atomic<u32>;

// The table is copied to shared memory once per workgroup: dynamic indexing
// into a uniform array is slow on some GPUs (measured ~8 ms at 65K on Intel gen-9).
var<workgroup> longTable: array<f32, TABLE>;
fn tableAt(i: u32) -> f32 { return longTable[i]; }

// GADGET-2 cubic-spline softened factor (a = m d f): Newtonian beyond hs.
fn splineFactor(r2: f32) -> f32 {
  let hs = split.hs;
  if (r2 >= hs * hs) {
    let inv = inverseSqrt(r2);
    return inv * inv * inv;
  }
  let u = sqrt(r2) / hs;
  let h3 = hs * hs * hs;
  if (u < 0.5) { return (10.666666667 + u * u * (32.0 * u - 38.4)) / h3; }
  return (21.333333333 - 48.0 * u + 38.4 * u * u - 10.666666667 * u * u * u - 0.066666667 / (u * u * u)) / h3;
}

// Short-range pull of mass m at offset d (without G): a = m d K(r) with
// K = spline-softened 1/r^3 (exact) minus the grid's long-range factor L(r)
// (smooth over ~rs, so it is tabulated in r^2). Zero beyond rcut.
fn shortForce(d: vec3f, m: f32) -> vec3f {
  let r2 = dot(d, d);
  let x = r2 * split.tableScale;
  if (x >= f32(TABLE - 1u)) { return vec3f(0.0); }
  let i = u32(x);
  let longPart = mix(tableAt(i), tableAt(i + 1u), x - f32(i));
  return d * (m * (splineFactor(r2) - longPart)); // self: d = 0 -> no force
}

fn longForce(p: vec2f) -> vec2f {
  let g = (p - split.origin) * split.invH - 0.5;
  let c = floor(g);
  let f = g - c;
  let ix = i32(c.x);
  let iy = i32(c.y);
  let G = i32(split.grid);
  if (ix >= 2 && iy >= 2 && ix + 3 < G && iy + 3 < G) {
    let k = u32(iy) * split.grid + u32(ix);
    return forceGrid[k] * ((1.0 - f.x) * (1.0 - f.y)) + forceGrid[k + 1u] * (f.x * (1.0 - f.y))
         + forceGrid[k + split.grid] * ((1.0 - f.x) * f.y) + forceGrid[k + split.grid + 1u] * (f.x * f.y);
  }
  // Outside the grid: everything as one point mass at the box center.
  let d = split.center - p;
  let r = inverseSqrt(dot(d, d) + 1e-12);
  return d * (params.G * split.totalMass * r * r * r);
}

@compute @workgroup_size(${FORCE_WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  if (lid.x == 0u) { atomicStore(&wgCount, 0u); }
  for (var i = lid.x; i < TABLE; i += ${FORCE_WG}u) { longTable[i] = split.table[i >> 2u][i & 3u]; }
  workgroupBarrier();

  let n = params.n;
  let k = gid.x;
  let leafBase = n - 1u;
  var count = 0u;

  if (k < n) {
    let p = posIn[k];
    var acc = vec3f(0.0);
    var node = 0u;
    loop {
      if (node == ${END}u) { break; }
      if (node >= leafBase) {
        let q = posIn[node - leafBase];
        acc += shortForce(q.xyz - p.xyz, q.w);
        count += 1u;
        node = escapeOf(node);
        continue;
      }
      let a = bitcast<vec4f>(nodes[2u * node]);
      let b = nodes[2u * node + 1u];
      let d = a.xyz - p.xyz;
      let d2 = dot(d, d);
      // Every body of the node is within off + size * sqrt(3)/2 of its com.
      let reach = bitcast<f32>(b.y) + bitcast<f32>(b.x) * 0.8661;
      let far = sqrt(d2) - reach;
      if (far > split.rcut) {
        node = b.w; // whole subtree beyond the cutoff: the grid covers it
        continue;
      }
      let crit = bitcast<f32>(b.x) * params.invTheta + bitcast<f32>(b.y);
      if (d2 > crit * crit) {
        acc += shortForce(d, a.w);
        count += 1u;
        node = b.w;
        continue;
      }
      let range = ranges[node];
      if (range.y - range.x < params.leafSize) {
        for (var j = range.x; j <= range.y; j++) {
          let q = posIn[j];
          acc += shortForce(q.xyz - p.xyz, q.w);
        }
        count += range.y - range.x + 1u;
        node = b.w;
        continue;
      }
      node = b.z;
    }

    let total = acc.xy * params.G + longForce(p.xy);
    let vi = velIn[k];
    let v = vi.xy + total * params.dt;
    velOut[k] = vec4f(v, vi.z, vi.w);
    posOut[k] = vec4f(p.xy + v * params.dt, p.z, p.w);
  }

  atomicAdd(&wgCount, count);
  workgroupBarrier();
  if (lid.x == 0u) { atomicAdd(&counter[0], (atomicLoad(&wgCount) + 32u) / 64u); }
}
`;
