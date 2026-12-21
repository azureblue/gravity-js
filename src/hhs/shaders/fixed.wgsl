// 64-bit fixed-point vectors: the integrator's state (positions, velocities).
//
// A value is a signed 64-bit integer in units of 2^-44 (world units), stored as
// h: the high 32 bits (signed, units of 2^-12) and l: the low 32 bits. Range
// ±2^19, resolution 5.7e-14: close to double precision for anything a scenario
// holds, and additions are exact integer operations that no shader compiler
// may reorder (unlike double-float tricks, which rely on exact float rounding).
//
// - fromF: a float increment, converted exactly (down to 2^-44).
// - toF: a difference of two fixed values as a float (relative error 2^-24).
// - mulShift: v * q / 2^S for the drift x += v dt with dt = q 2^-S, in integer
//   arithmetic: no float rounding that would repeat every step (a float v dt
//   would err by the same 6e-8 relative on every step of a steady orbit).
struct Fix {
  h: vec3i,
  l: vec3u,
};

const HI_UNIT: f32 = 0.000244140625;            // 2^-12
const LO_UNIT: f32 = 5.684341886080802e-14;     // 2^-44

fn fixAdd(a: Fix, b: Fix) -> Fix {
  let l = a.l + b.l;
  let carry = vec3i(select(vec3u(0u), vec3u(1u), l < a.l));
  return Fix(a.h + b.h + carry, l);
}

fn fixSub(a: Fix, b: Fix) -> Fix {
  let borrow = vec3i(select(vec3u(0u), vec3u(1u), a.l < b.l));
  return Fix(a.h - b.h - borrow, a.l - b.l);
}

// Two's complement negation, per component where `neg`.
fn fixNegWhere(a: Fix, neg: vec3<bool>) -> Fix {
  let l = select(a.l, ~a.l + vec3u(1u), neg);
  let h = select(a.h, ~a.h + vec3i(select(vec3u(0u), vec3u(1u), a.l == vec3u(0u))), neg);
  return Fix(h, l);
}

fn toF(a: Fix) -> vec3f {
  let neg = a.h < vec3i(0);
  let m = fixNegWhere(a, neg); // magnitude: converting a negative value's low word directly would cancel
  let f = vec3f(m.h) * HI_UNIT + vec3f(m.l) * LO_UNIT;
  return select(f, -f, neg);
}

// Exact for |f| < 2^19 (the fractional part of a non-negative float is exact; a
// negative one is converted as its magnitude and negated).
fn fromF(f: vec3f) -> Fix {
  let neg = f < vec3f(0.0);
  let s = abs(f) * 4096.0;
  let h = floor(s);
  let r = s - h;
  return fixNegWhere(Fix(vec3i(h), vec3u(r * 4294967296.0)), neg);
}

// (h, l) * q / 2^S rounded to nearest (q < 2^24), for one component.
fn mulShift1(h: i32, l: u32, q: u32, S: u32) -> vec2u {
  let neg = h < 0;
  var lo = l;
  var hi = bitcast<u32>(h);
  if (neg) {
    hi = ~hi + select(0u, 1u, lo == 0u);
    lo = ~lo + 1u;
  }
  let a = array<u32, 4>(lo & 0xffffu, lo >> 16u, hi & 0xffffu, hi >> 16u);
  let q0 = q & 0xfffu;
  let q1 = q >> 12u;
  // 16-bit limbs of the 88-bit product (sums stay below 2^20 before normalizing).
  var r = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
  for (var i = 0u; i < 4u; i++) {
    let t = a[i] * q0;
    r[i] += t & 0xffffu;
    r[i + 1u] += t >> 16u;
    let u = a[i] * q1; // at bit 16 i + 12
    r[i] += (u & 0xfu) << 12u;
    r[i + 1u] += (u >> 4u) & 0xffffu;
    r[i + 2u] += u >> 20u;
  }
  if (S > 0u && S <= 112u) {
    let b = S - 1u;
    r[b / 16u] += 1u << (b % 16u);
  }
  for (var k = 0u; k < 7u; k++) {
    r[k + 1u] += r[k] >> 16u;
    r[k] &= 0xffffu;
  }
  var o = array<u32, 4>(0u, 0u, 0u, 0u);
  for (var j = 0u; j < 4u; j++) {
    let bit = S + 16u * j;
    let L = bit / 16u;
    let off = bit % 16u;
    var v = 0u;
    if (L < 8u) { v = r[L] >> off; }
    if (off > 0u && L + 1u < 8u) { v |= r[L + 1u] << (16u - off); }
    o[j] = v & 0xffffu;
  }
  var rl = o[0] | (o[1] << 16u);
  var rh = o[2] | (o[3] << 16u);
  if (neg) {
    rh = ~rh + select(0u, 1u, rl == 0u);
    rl = ~rl + 1u;
  }
  return vec2u(rl, rh);
}

fn mulShift(v: Fix, q: u32, S: u32) -> Fix {
  let x = mulShift1(v.h.x, v.l.x, q, S);
  let y = mulShift1(v.h.y, v.l.y, q, S);
  let z = mulShift1(v.h.z, v.l.z, q, S);
  return Fix(bitcast<vec3i>(vec3u(x.y, y.y, z.y)), vec3u(x.x, y.x, z.x));
}
