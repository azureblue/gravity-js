// WGSL kernels for a fully-GPU Barnes–Hut step (2D, 32-bit Morton codes).
//
// Per step:
//   bounds    -> AABB of all bodies (workgroup reduce + atomics on order-preserving uint floats)
//   morton    -> 32-bit Morton key per body, value = body index
//   sort x8   -> LSD radix sort, 4 bits per pass: local rank + block histogram, scan, scatter
//   gather    -> reorder pos/vel into Morton order (coherent traversal + memory access)
//   build     -> Karras 2012 binary radix tree over the sorted keys (one thread per internal node)
//   aggregate -> bottom-up mass / center of mass / AABB (one thread per leaf, atomic flags)
//   force     -> per-body stack traversal with the opening test, then kick + drift
//
// Tree node numbering: internal nodes 0..n-2 (0 is the root), leaf k is n-1+k.
// Body layout as in the all-pairs page: pos = (x, y, z, mass), vel = (vx, vy, vz, w)
// where w is carried along untouched (a stable id is handy for debugging).

export const WG = 256; // workgroup size for the bulk kernels
export const FORCE_WG = 64; // traversal is divergent: smaller groups waste less
export const RADIX_BITS = 4;
export const RADIX_PASSES = 32 / RADIX_BITS;
export const NODE_ATOMIC_STRIDE = 10; // com.xyz, mass, min.xyz, max.xyz
export const STACK_SIZE = 64;
export const SORT_KPT = 4; // keys per thread in the radix sort
export const SORT_BLOCK = WG * SORT_KPT;
export const END = 0xffffffff; // rope terminator

const params = /* wgsl */ `
struct Params {
  n: u32,
  numBlocks: u32,
  dt: f32,
  G: f32,
  eps2: f32,
  invTheta: f32,
  leafSize: u32,  // ropes traversal: nodes with <= leafSize bodies are summed directly
  sortBlocks: u32, // radix sort blocks of SORT_BLOCK keys
};
@group(0) @binding(0) var<uniform> params: Params;
`;

// Floats -> uints with the same ordering, so atomicMax works on floats.
const floatOrder = /* wgsl */ `
fn f2u(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}
fn u2f(u: u32) -> f32 {
  return bitcast<f32>(select(~u, u & 0x7fffffffu, (u & 0x80000000u) != 0u));
}
`;

// bounds[0..2] = max (as f2u), bounds[3..5] = ~min (as ~f2u), so that both use
// atomicMax and a zero-cleared buffer is the identity.
export const boundsWGSL = /* wgsl */ `
${params}
${floatOrder}
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> bounds: array<atomic<u32>, 8>;

var<workgroup> smin: array<vec3f, ${WG}>;
var<workgroup> smax: array<vec3f, ${WG}>;

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let p = pos[min(gid.x, params.n - 1u)].xyz; // out-of-range threads repeat a real body
  smin[t] = p;
  smax[t] = p;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s >>= 1u) {
    if (t < s) {
      smin[t] = min(smin[t], smin[t + s]);
      smax[t] = max(smax[t], smax[t + s]);
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let mn = smin[0];
    let mx = smax[0];
    atomicMax(&bounds[0], f2u(mx.x));
    atomicMax(&bounds[1], f2u(mx.y));
    atomicMax(&bounds[2], f2u(mx.z));
    atomicMax(&bounds[3], ~f2u(mn.x));
    atomicMax(&bounds[4], ~f2u(mn.y));
    atomicMax(&bounds[5], ~f2u(mn.z));
  }
}
`;

export const mortonWGSL = /* wgsl */ `
${params}
${floatOrder}
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> bounds: array<u32, 8>;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;
@group(0) @binding(4) var<storage, read_write> vals: array<u32>;

fn spread16(x: u32) -> u32 {
  var v = x & 0xffffu;
  v = (v | (v << 8u)) & 0x00ff00ffu;
  v = (v | (v << 4u)) & 0x0f0f0f0fu;
  v = (v | (v << 2u)) & 0x33333333u;
  v = (v | (v << 1u)) & 0x55555555u;
  return v;
}

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.n) { return; }
  let mx = vec2f(u2f(bounds[0]), u2f(bounds[1]));
  let mn = vec2f(u2f(~bounds[3]), u2f(~bounds[4]));
  // Square domain so Morton cells are square.
  let size = max(max(mx.x - mn.x, mx.y - mn.y), 1e-20) * 1.0001;
  let q = clamp((pos[i].xy - mn) / size * 65536.0, vec2f(0.0), vec2f(65535.0));
  keys[i] = spread16(u32(q.x)) | (spread16(u32(q.y)) << 1u);
  vals[i] = i;
}
`;

// Radix sort, pass 1: per-block stable local rank + per-block digit histogram.
// A block is SORT_BLOCK keys; each thread owns SORT_KPT consecutive keys.
// The 16 digit counters are packed as 16-bit fields in two vec4u, so one
// Hillis–Steele scan over the threads ranks all 16 digits at once.
export const sortLocalWGSL = /* wgsl */ `
${params}
struct Pass { shift: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(1) var<uniform> pass_: Pass;
@group(0) @binding(2) var<storage, read> keysIn: array<u32>;
@group(0) @binding(3) var<storage, read_write> hist: array<u32>;
@group(0) @binding(4) var<storage, read_write> rank: array<u32>;

var<workgroup> s0: array<vec4u, ${WG}>;
var<workgroup> s1: array<vec4u, ${WG}>;

fn field(a: vec4u, b: vec4u, d: u32) -> u32 {
  let w = d >> 1u;
  let word = select(b[w & 3u], a[w & 3u], w < 4u);
  return (word >> ((d & 1u) * 16u)) & 0xffffu;
}

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let t = lid.x;
  let n = params.n;
  let first = wid.x * ${SORT_BLOCK}u + t * ${SORT_KPT}u;

  // Count this thread's keys per digit, and each key's rank within the thread.
  var w = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
  var digits: array<u32, ${SORT_KPT}>;
  var inner: array<u32, ${SORT_KPT}>;
  for (var e = 0u; e < ${SORT_KPT}u; e++) {
    let i = first + e;
    let d = (keysIn[min(i, n - 1u)] >> pass_.shift) & 15u;
    digits[e] = d;
    let sh = (d & 1u) * 16u;
    inner[e] = (w[d >> 1u] >> sh) & 0xffffu;
    if (i < n) { w[d >> 1u] += 1u << sh; }
  }
  let own0 = vec4u(w[0], w[1], w[2], w[3]);
  let own1 = vec4u(w[4], w[5], w[6], w[7]);
  s0[t] = own0;
  s1[t] = own1;
  workgroupBarrier();

  for (var off = 1u; off < ${WG}u; off <<= 1u) {
    var a = s0[t];
    var b = s1[t];
    if (t >= off) {
      a += s0[t - off];
      b += s1[t - off];
    }
    workgroupBarrier();
    s0[t] = a;
    s1[t] = b;
    workgroupBarrier();
  }

  let ex0 = s0[t] - own0; // exclusive prefix
  let ex1 = s1[t] - own1;
  for (var e = 0u; e < ${SORT_KPT}u; e++) {
    let i = first + e;
    if (i < n) { rank[i] = field(ex0, ex1, digits[e]) + inner[e]; }
  }
  if (t < 16u) {
    hist[t * params.sortBlocks + wid.x] = field(s0[${WG - 1}], s1[${WG - 1}], t);
  }
}
`;

// Radix sort, pass 2: exclusive scan of the digit-major histogram
// (16 * numBlocks entries) in a single workgroup.
export const sortScanWGSL = /* wgsl */ `
${params}
@group(0) @binding(3) var<storage, read_write> hist: array<u32>;

var<workgroup> s: array<u32, ${WG}>;

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let m = 16u * params.sortBlocks;
  let per = (m + ${WG - 1}u) / ${WG}u;
  let start = min(t * per, m);
  let end = min(start + per, m);

  var sum = 0u;
  for (var k = start; k < end; k++) { sum += hist[k]; }
  s[t] = sum;
  workgroupBarrier();
  for (var off = 1u; off < ${WG}u; off <<= 1u) {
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
`;

// Radix sort, pass 3: scatter to global position = digit/block offset + local rank.
export const sortScatterWGSL = /* wgsl */ `
${params}
struct Pass { shift: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(1) var<uniform> pass_: Pass;
@group(0) @binding(2) var<storage, read> keysIn: array<u32>;
@group(0) @binding(3) var<storage, read> hist: array<u32>;
@group(0) @binding(4) var<storage, read> rank: array<u32>;
@group(0) @binding(5) var<storage, read> valsIn: array<u32>;
@group(0) @binding(6) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(7) var<storage, read_write> valsOut: array<u32>;

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  for (var e = 0u; e < ${SORT_KPT}u; e++) {
    // Strided so neighbouring threads touch neighbouring keys.
    let i = wid.x * ${SORT_BLOCK}u + e * ${WG}u + lid.x;
    if (i < params.n) {
      let key = keysIn[i];
      let digit = (key >> pass_.shift) & 15u;
      let dst = hist[digit * params.sortBlocks + wid.x] + rank[i];
      keysOut[dst] = key;
      valsOut[dst] = valsIn[i];
    }
  }
}
`;

export const gatherWGSL = /* wgsl */ `
${params}
@group(0) @binding(1) var<storage, read> vals: array<u32>;
@group(0) @binding(2) var<storage, read> posIn: array<vec4f>;
@group(0) @binding(3) var<storage, read> velIn: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> posOut: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> velOut: array<vec4f>;

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k >= params.n) { return; }
  let src = vals[k];
  posOut[k] = posIn[src];
  velOut[k] = velIn[src];
}
`;

// Karras 2012, "Maximizing Parallelism in the Construction of BVHs, Octrees,
// and k-d Trees". Duplicate keys are disambiguated by index.
export const buildWGSL = /* wgsl */ `
${params}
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

@compute @workgroup_size(${WG})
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
`;

// Bottom-up: one thread per leaf climbs towards the root. At each node the
// first arriving thread stops; the second (both children done) computes the
// node. Child data is exchanged through atomics so it is coherent across
// workgroups. The traversal-friendly node record is written to `nodes`:
//   nodes[2i]   = (com.xyz, mass)                     as bits
//   nodes[2i+1] = (size, |com - box center|, left, escape)  (.w is set by the escape pass;
//                 the right child is escape[left])
export const aggregateWGSL = /* wgsl */ `
${params}
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> children: array<vec2u>;
@group(0) @binding(3) var<storage, read> parent: array<u32>;
@group(0) @binding(4) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> nodeData: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> nodes: array<vec4u>;

const S: u32 = ${NODE_ATOMIC_STRIDE}u;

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

@compute @workgroup_size(${WG})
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
`;

// Traversal + integration. A node is used as a single mass if
//   |com - p| > size / theta + |com - box center|
// (the second term guards against a body sitting inside a lopsided node).
// Reads the sorted state (posIn/velIn) and writes the next state (posOut/velOut).
export const forceWGSL = /* wgsl */ `
${params}
@group(0) @binding(1) var<storage, read> posIn: array<vec4f>;
@group(0) @binding(2) var<storage, read> velIn: array<vec4f>;
@group(0) @binding(3) var<storage, read> nodes: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> posOut: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> velOut: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> counter: array<atomic<u32>, 4>;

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

var<workgroup> wgCount: atomic<u32>;

@compute @workgroup_size(${FORCE_WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  if (lid.x == 0u) { atomicStore(&wgCount, 0u); }
  workgroupBarrier();

  let n = params.n;
  let k = gid.x;
  let eps2 = params.eps2;
  let leafBase = n - 1u;
  var count = 0u;

  if (k < n) {
    let p = posIn[k];
    var acc = vec3f(0.0);

    var stack: array<u32, ${STACK_SIZE}>;
    var sp = 0u;
    if (n == 1u) { sp = 0u; } else { stack[0] = 0u; sp = 1u; }

    while (sp > 0u) {
      sp -= 1u;
      let node = stack[sp];
      let a = bitcast<vec4f>(nodes[2u * node]);
      let b = nodes[2u * node + 1u];
      let d = a.xyz - p.xyz;
      let d2 = dot(d, d);
      let crit = bitcast<f32>(b.x) * params.invTheta + bitcast<f32>(b.y);
      if (d2 > crit * crit || sp + 2u > ${STACK_SIZE}u) {
        // Far enough (or out of stack): whole node as one mass.
        let r = inverseSqrt(d2 + eps2);
        acc += d * (a.w * r * r * r);
        count += 1u;
      } else {
        for (var c = 0u; c < 2u; c++) {
          let child = select(b.z, escapeOf(b.z), c == 1u); // right = escape(left)
          if (child >= leafBase) {
            let q = posIn[child - leafBase];
            let dq = q.xyz - p.xyz;
            let r = inverseSqrt(dot(dq, dq) + eps2); // self: dq = 0 -> no force
            acc += dq * (q.w * r * r * r);
            count += 1u;
          } else {
            stack[sp] = child;
            sp += 1u;
          }
        }
      }
    }

    let vi = velIn[k];
    let v = vi.xyz + acc * (params.G * params.dt);
    velOut[k] = vec4f(v, vi.w);
    posOut[k] = vec4f(p.xyz + v * params.dt, p.w);
  }

  // Interaction counter (in units of 64 to avoid u32 overflow).
  atomicAdd(&wgCount, count);
  workgroupBarrier();
  if (lid.x == 0u) { atomicAdd(&counter[0], (atomicLoad(&wgCount) + 32u) / 64u); }
}
`;

// Group traversal (Bonsai-style). The FORCE_WG consecutive bodies of a
// workgroup are close together (Morton order), so they walk the tree together:
//  - the opening test uses the distance from a node's com to the group's AABB,
//    which is conservative for every body in the group;
//  - nodes are processed in batches of FORCE_WG from a shared stack;
//  - accepted nodes and leaf bodies go into a shared interaction list that all
//    threads then evaluate against their own body (like an all-pairs tile:
//    broadcast reads from shared memory, no divergence).
export const GROUP_STACK_CAP = 1536;
export const GROUP_LIST_CAP = 384;

export const forceGroupWGSL = /* wgsl */ `
${params}
@group(0) @binding(1) var<storage, read> posIn: array<vec4f>;
@group(0) @binding(2) var<storage, read> velIn: array<vec4f>;
@group(0) @binding(3) var<storage, read> nodes: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> posOut: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> velOut: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> counter: array<atomic<u32>, 4>;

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

const G: u32 = ${FORCE_WG}u;
const STACK_CAP: u32 = ${GROUP_STACK_CAP}u;
const LIST_CAP: u32 = ${GROUP_LIST_CAP}u;

var<workgroup> gmin: array<vec3f, G>;
var<workgroup> gmax: array<vec3f, G>;
var<workgroup> stack: array<u32, STACK_CAP>;
var<workgroup> list: array<vec4f, LIST_CAP>;
var<workgroup> stackTop: atomic<u32>;
var<workgroup> listTop: atomic<u32>;
var<workgroup> uStack: u32;
var<workgroup> uList: u32;

fn pushList(v: vec4f) {
  list[atomicAdd(&listTop, 1u)] = v;
}

@compute @workgroup_size(G)
fn main(@builtin(global_invocation_id) gid: vec3u,
        @builtin(local_invocation_id) lid: vec3u,
        @builtin(workgroup_id) wid: vec3u) {
  let t = lid.x;
  let n = params.n;
  let k = gid.x;
  let eps2 = params.eps2;
  let leafBase = n - 1u;
  let groupFirst = min(wid.x * G, n - 1u);
  // Out-of-range threads stand in for the group's first body (keeps the box tight).
  let p = posIn[select(groupFirst, k, k < n)];

  // Group bounding box.
  gmin[t] = p.xyz;
  gmax[t] = p.xyz;
  workgroupBarrier();
  for (var s = G / 2u; s > 0u; s >>= 1u) {
    if (t < s) {
      gmin[t] = min(gmin[t], gmin[t + s]);
      gmax[t] = max(gmax[t], gmax[t + s]);
    }
    workgroupBarrier();
  }
  let bmin = gmin[0];
  let bmax = gmax[0];

  if (t == 0u) {
    stack[0] = 0u; // root
    atomicStore(&stackTop, select(1u, 0u, n < 2u));
    atomicStore(&listTop, 0u);
  }
  workgroupBarrier();

  var acc = vec3f(0.0);
  var total = 0u;
  loop {
    if (t == 0u) {
      uStack = min(atomicLoad(&stackTop), STACK_CAP);
      uList = atomicLoad(&listTop);
    }
    let sc = workgroupUniformLoad(&uStack);
    let lc = workgroupUniformLoad(&uList);

    // Evaluate the list when it might not fit another batch, or at the end.
    if (lc > LIST_CAP - 2u * G || (sc == 0u && lc > 0u)) {
      for (var i = 0u; i < lc; i++) {
        let q = list[i];
        let d = q.xyz - p.xyz;
        let r = inverseSqrt(dot(d, d) + eps2); // self: d = 0 -> no force
        acc += d * (q.w * r * r * r);
      }
      total += lc;
      workgroupBarrier();
      if (t == 0u) { atomicStore(&listTop, 0u); }
      workgroupBarrier();
    }
    if (sc == 0u) { break; }

    // Pop a batch (sized so pushes can't overflow unless the stack is full).
    let take = min(min(sc, G), max(STACK_CAP - sc, 1u));
    let base = sc - take;
    var node = 0u;
    if (t < take) { node = stack[base + t]; }
    workgroupBarrier();
    if (t == 0u) { atomicStore(&stackTop, base); }
    workgroupBarrier();

    if (t < take) {
      let a = bitcast<vec4f>(nodes[2u * node]);
      let b = nodes[2u * node + 1u];
      let crit = bitcast<f32>(b.x) * params.invTheta + bitcast<f32>(b.y);
      let dv = max(max(bmin - a.xyz, a.xyz - bmax), vec3f(0.0));
      if (dot(dv, dv) > crit * crit) {
        pushList(a); // far from the whole group: one mass
      } else {
        for (var c = 0u; c < 2u; c++) {
          let child = select(b.z, escapeOf(b.z), c == 1u); // right = escape(left)
          if (child >= leafBase) {
            pushList(posIn[child - leafBase]);
          } else {
            let slot = atomicAdd(&stackTop, 1u);
            if (slot < STACK_CAP) {
              stack[slot] = child;
            } else {
              pushList(bitcast<vec4f>(nodes[2u * child])); // stack full: approximate
            }
          }
        }
      }
    }
    workgroupBarrier();
  }

  if (k < n) {
    let vi = velIn[k];
    let v = vi.xyz + acc * (params.G * params.dt);
    velOut[k] = vec4f(v, vi.w);
    posOut[k] = vec4f(p.xyz + v * params.dt, p.w);
  }
  if (t == 0u) {
    let valid = min(G, n - min(wid.x * G, n));
    atomicAdd(&counter[0], (total * valid + 32u) / 64u);
  }
}
`;

// Ropes for stackless traversal: the escape of a node is where to continue
// after it is done (accepted, or its subtree finished): the right sibling of the
// nearest ancestor-or-self that is a left child; END past the root.
// One thread per node, internal and leaf (2n - 1 in total). Stored in the node
// buffer (see escapeOf), so traversal kernels need no extra binding.
export const escapeWGSL = /* wgsl */ `
${params}
@group(0) @binding(1) var<storage, read> children: array<vec2u>;
@group(0) @binding(2) var<storage, read> parent: array<u32>;
@group(0) @binding(4) var<storage, read_write> nodeWords: array<u32>; // the nodes buffer, as u32

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let u = gid.x;
  let leafBase = params.n - 1u;
  if (u >= 2u * params.n - 1u) { return; }
  var cur = u;
  var esc = ${END}u;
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
`;

// Stackless per-body traversal along ropes. No per-thread stack (which GPUs
// with few registers spill to slow scratch memory). Nodes that must be opened
// but cover <= leafSize bodies are summed directly over their contiguous
// range of sorted bodies.
export const forceRopesWGSL = /* wgsl */ `
${params}
@group(0) @binding(1) var<storage, read> posIn: array<vec4f>;
@group(0) @binding(2) var<storage, read> velIn: array<vec4f>;
@group(0) @binding(3) var<storage, read> nodes: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> posOut: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> velOut: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> counter: array<atomic<u32>, 4>;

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
@group(0) @binding(7) var<storage, read> ranges: array<vec2u>;

var<workgroup> wgCount: atomic<u32>;

@compute @workgroup_size(${FORCE_WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  if (lid.x == 0u) { atomicStore(&wgCount, 0u); }
  workgroupBarrier();

  let n = params.n;
  let k = gid.x;
  let eps2 = params.eps2;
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
        let d = q.xyz - p.xyz;
        let r = inverseSqrt(dot(d, d) + eps2); // self: d = 0 -> no force
        acc += d * (q.w * r * r * r);
        count += 1u;
        node = escapeOf(node);
        continue;
      }
      let a = bitcast<vec4f>(nodes[2u * node]);
      let b = nodes[2u * node + 1u];
      let d = a.xyz - p.xyz;
      let d2 = dot(d, d);
      let crit = bitcast<f32>(b.x) * params.invTheta + bitcast<f32>(b.y);
      if (d2 > crit * crit) {
        let r = inverseSqrt(d2 + eps2);
        acc += d * (a.w * r * r * r);
        count += 1u;
        node = b.w;
        continue;
      }
      let range = ranges[node];
      if (range.y - range.x < params.leafSize) {
        for (var j = range.x; j <= range.y; j++) {
          let q = posIn[j];
          let dq = q.xyz - p.xyz;
          let r = inverseSqrt(dot(dq, dq) + eps2);
          acc += dq * (q.w * r * r * r);
        }
        count += range.y - range.x + 1u;
        node = b.w;
        continue;
      }
      node = b.z; // open: descend into the left child
    }

    let vi = velIn[k];
    let v = vi.xyz + acc * (params.G * params.dt);
    velOut[k] = vec4f(v, vi.w);
    posOut[k] = vec4f(p.xyz + v * params.dt, p.w);
  }

  atomicAdd(&wgCount, count);
  workgroupBarrier();
  if (lid.x == 0u) { atomicAdd(&counter[0], (atomicLoad(&wgCount) + 32u) / 64u); }
}
`;
