// Traversal + integration. A node is used as a single mass if
//   |com - p| > size / theta + |com - box center|
// (the second term guards against a body sitting inside a lopsided node).
// Reads the sorted state (posIn/velIn) and writes the next state (posOut/velOut).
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

var<workgroup> wgCount: atomic<u32>;

@compute @workgroup_size(FORCE_WG)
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

    var stack: array<u32, STACK_SIZE>;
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
      if (d2 > crit * crit || sp + 2u > STACK_SIZE) {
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
    let v = vi.xyz + acc * (params.G * clock.kick);
    velOut[k] = vec4f(v, vi.w);
    posOut[k] = vec4f(p.xyz + v * clock.dt, p.w);
  }

  // Interaction counter (in units of 64 to avoid u32 overflow).
  atomicAdd(&wgCount, count);
  workgroupBarrier();
  if (lid.x == 0u) { atomicAdd(&counter[0], (atomicLoad(&wgCount) + 32u) / 64u); }
}
