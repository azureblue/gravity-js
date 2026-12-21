// Group traversal (Bonsai-style). The FORCE_WG consecutive bodies of a
// workgroup are close together (Morton order), so they walk the tree together:
//  - the opening test uses the distance from a node's com to the group's AABB,
//    which is conservative for every body in the group;
//  - nodes are processed in batches of FORCE_WG from a shared stack;
//  - accepted nodes and leaf bodies go into a shared interaction list that all
//    threads then evaluate against their own body (like an all-pairs tile:
//    broadcast reads from shared memory, no divergence).
#include "params.wgsl"
@group(0) @binding(1) var<storage, read> posIn: array<vec4f>;
@group(0) @binding(2) var<storage, read> velIn: array<vec4f>;
@group(0) @binding(3) var<storage, read> nodes: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> posOut: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> velOut: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> counter: array<atomic<u32>, 4>;
#include "../../shaders/step.wgsl"
@group(0) @binding(10) var<storage, read> clock: StepClock; // this step's dt and kick (src/stepcontrol.js)

#include "escape_of.wgsl"

const G: u32 = FORCE_WG;
const STACK_CAP: u32 = GROUP_STACK_CAP;
const LIST_CAP: u32 = GROUP_LIST_CAP;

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
    let v = vi.xyz + acc * (params.G * clock.kick);
    velOut[k] = vec4f(v, vi.w);
    posOut[k] = vec4f(p.xyz + v * clock.dt, p.w);
  }
  if (t == 0u) {
    let valid = min(G, n - min(wid.x * G, n));
    atomicAdd(&counter[0], (total * valid + 32u) / 64u);
  }
}
