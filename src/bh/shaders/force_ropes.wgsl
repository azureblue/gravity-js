// Stackless per-body traversal along ropes. No per-thread stack (which GPUs
// with few registers spill to slow scratch memory). Nodes that must be opened
// but cover <= leafSize bodies are summed directly over their contiguous
// range of sorted bodies.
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
@group(0) @binding(7) var<storage, read> ranges: array<vec2u>;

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
    var node = 0u;
    loop {
      if (node == END) { break; }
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
    let v = vi.xyz + acc * (params.G * clock.kick);
    velOut[k] = vec4f(v, vi.w);
    posOut[k] = vec4f(p.xyz + v * clock.dt, p.w);
  }

  atomicAdd(&wgCount, count);
  workgroupBarrier();
  if (lid.x == 0u) { atomicAdd(&counter[0], (atomicLoad(&wgCount) + 32u) / 64u); }
}
