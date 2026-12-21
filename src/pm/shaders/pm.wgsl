// 2D particle-mesh (PM) gravity solver with isolated boundaries.
//
// Constants from JavaScript (withConsts): G (cells per side), N = 2G (FFT size),
// LOGN = log2(N), WG (workgroup size).
//
// Grid: G x G cells covering the simulation box (cell size h). The FFT grid is
// N = 2G per axis (zero padding, Hockney & Eastwood), so the convolution with
// the Green's function is non-periodic: no image systems.
//
// Per step:
//   deposit      CIC mass assignment, fixed-point u32 atomics (no float atomics in WGSL)
// TreePM mode (rs > 0): Green = -erf(r / 2rs) / r (long-range part of 1/r),
// divided by the CIC window in Fourier space (see greenDeconvolve).
//
//   rowsForward  FFT of the G non-zero rows (padding columns/rows are implicit zeros)
//   transpose    G x N -> N x G (16x16 shared-memory tiles, so columns become contiguous rows)
//   convolveT    per (former) column: forward FFT -> multiply by FFT(Green) -> inverse FFT.
//                FFT(Green) is symmetric in x/y, so it needs no transpose.
//   transpose    back to G x N
//   rowsInverse  inverse FFT of the G rows we need -> potential phi on the G x G grid
//   gradient     force grid = -grad(phi), 4-point central differences
//   integrate    CIC interpolation of the force (same weights as deposit), plus the exact
//                pull of the few heavy bodies, then kick + drift. Bodies outside the grid
//                feel the light mass as a point at the box center.
//
// Heavy bodies (galaxy cores, stars, planets; stored first) are kept off the
// grid: a point mass on a grid pushes itself depending on where it sits in its
// cell, which visibly kicks a body that holds half the system's mass. Everyone
// gets their pull by direct summation instead (cost N x heavy, tiny).
//
// Each FFT line is done by one workgroup in shared memory (radix-2 DIT), so
// N <= 2048 (2048 complex f32 = 16 KiB, the default workgroup storage limit).
const PI: f32 = 3.14159265358979;

struct Params {
  count: u32,
  heavy: u32,        // bodies [0, heavy) are summed directly, not deposited
  origin: vec2f,     // world position of the grid corner
  h: f32,            // cell size
  invH: f32,
  dt: f32,
  gconst: f32,
  massScale: f32,    // fixed-point units per unit mass
  invMassScale: f32,
  eps: f32,          // softening in the Green's function
  lightMass: f32,    // mass on the grid (for bodies outside it)
  center: vec2f,     // box center (for bodies outside the grid)
  rs: f32,           // > 0: TreePM long-range split scale (Green = -erf(r / 2rs) / r)
  _p2: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> posR: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> posRW: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> massAtomic: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> massR: array<u32>;
@group(0) @binding(6) var<storage, read_write> work: array<vec2f>;
@group(0) @binding(7) var<storage, read_write> greenRW: array<vec2f>;
@group(0) @binding(8) var<storage, read> greenR: array<vec2f>;
@group(0) @binding(9) var<storage, read_write> phiRW: array<f32>;
@group(0) @binding(10) var<storage, read> phiR: array<f32>;
@group(0) @binding(11) var<storage, read_write> forceRW: array<vec2f>;
@group(0) @binding(12) var<storage, read> forceR: array<vec2f>;
@group(0) @binding(13) var<storage, read> heavyR: array<vec4f>; // snapshot of heavy positions
@group(0) @binding(15) var<storage, read_write> workT: array<vec2f>; // N x G (transposed)
#include "../../shaders/step.wgsl"
@group(0) @binding(16) var<storage, read> clock: StepClock; // this step's dt and kick (src/stepcontrol.js)

// ---------------- FFT (one line per workgroup, in shared memory) ----------------

var<workgroup> sbuf: array<vec2f, N>;

fn rev(e: u32) -> u32 { return reverseBits(e) >> (32u - LOGN); }
fn cmul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

// Expects sbuf in bit-reversed order; leaves it in natural order.
// dir = 1: forward (e^{-i...}), dir = -1: inverse (unnormalized).
// Radix-2^2: each thread does two radix-2 stages on 4 values in registers, so
// there is one barrier (and one shared-memory round trip) per two stages.
fn fft(t: u32, dir: f32) {
  var s = 0u;
  for (; s + 1u < LOGN; s += 2u) {
    let h = 1u << s;
    for (var g = t; g < N / 4u; g += WG) {
      let pos = g & (h - 1u);
      let i = ((g >> s) << (s + 2u)) + pos; // block of 4h
      let a0 = sbuf[i];
      let a1 = sbuf[i + h];
      let a2 = sbuf[i + 2u * h];
      let a3 = sbuf[i + 3u * h];
      // Stage s: pairs (a0, a1), (a2, a3), twiddle e^{-i dir pi pos / h}.
      let ang1 = -dir * PI * f32(pos) / f32(h);
      let w1 = vec2f(cos(ang1), sin(ang1));
      let t1 = cmul(w1, a1);
      let t3 = cmul(w1, a3);
      let b0 = a0 + t1;
      let b1 = a0 - t1;
      let b2 = a2 + t3;
      let b3 = a2 - t3;
      // Stage s+1: pairs (b0, b2) with w2 = e^{-i dir pi pos / 2h}, (b1, b3) with w2 * (-i dir).
      let ang2 = -dir * PI * f32(pos) / f32(2u * h);
      let w2 = vec2f(cos(ang2), sin(ang2));
      let w3 = vec2f(w2.y, -w2.x) * dir;
      let t2 = cmul(w2, b2);
      let t4 = cmul(w3, b3);
      sbuf[i] = b0 + t2;
      sbuf[i + 2u * h] = b0 - t2;
      sbuf[i + h] = b1 + t4;
      sbuf[i + 3u * h] = b1 - t4;
    }
    workgroupBarrier();
  }
  if (s < LOGN) {
    // Odd log2(N): one last radix-2 stage.
    let half = 1u << s;
    for (var b = t; b < N / 2u; b += WG) {
      let pos = b & (half - 1u);
      let i = ((b >> s) << (s + 1u)) + pos;
      let j = i + half;
      let ang = -dir * PI * f32(pos) / f32(half);
      let tw = cmul(vec2f(cos(ang), sin(ang)), sbuf[j]);
      let u = sbuf[i];
      sbuf[i] = u + tw;
      sbuf[j] = u - tw;
    }
    workgroupBarrier();
  }
}

// ---------------- deposit ----------------

fn cic(p: vec2f) -> vec4f {
  // Cell centers are at (c + 0.5) h. Returns (ix, iy, fx, fy).
  let g = (p - params.origin) * params.invH - 0.5;
  let c = floor(g);
  return vec4f(c, g - c);
}

@compute @workgroup_size(WG)
fn deposit(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= params.count) { return; }
  // When N is a power of two, visit bodies in a scrambled order (odd multiplier
  // mod 2^k is a bijection): if bodies are spatially sorted (TreePM), neighbouring
  // threads would otherwise hit the same cells and serialize on the atomics.
  let n = params.count;
  let i = select(gid.x, (gid.x * 2654435761u) & (n - 1u), (n & (n - 1u)) == 0u);
  if (i < params.heavy) { return; }
  let p = posR[i];
  let c = cic(p.xy);
  let ix = i32(c.x);
  let iy = i32(c.y);
  if (ix < 0 || iy < 0 || ix + 1 >= i32(G) || iy + 1 >= i32(G)) { return; }
  let m = p.w * params.massScale;
  let fx = c.z;
  let fy = c.w;
  let k = u32(iy) * G + u32(ix);
  atomicAdd(&massAtomic[k], u32(m * (1.0 - fx) * (1.0 - fy) + 0.5));
  atomicAdd(&massAtomic[k + 1u], u32(m * fx * (1.0 - fy) + 0.5));
  atomicAdd(&massAtomic[k + G], u32(m * (1.0 - fx) * fy + 0.5));
  atomicAdd(&massAtomic[k + G + 1u], u32(m * fx * fy + 0.5));
}

// ---------------- FFT passes ----------------

@compute @workgroup_size(WG)
fn rowsForward(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let r = wid.x; // 0..G-1
  let t = lid.x;
  for (var e = t; e < N; e += WG) {
    var v = 0.0;
    if (e < G) { v = f32(massR[r * G + e]) * params.invMassScale; }
    sbuf[rev(e)] = vec2f(v, 0.0);
  }
  workgroupBarrier();
  fft(t, 1.0);
  for (var e = t; e < N; e += WG) { work[r * N + e] = sbuf[e]; }
}

var<workgroup> tile: array<vec2f, 272>; // 16 x 17 (padded against bank conflicts)

// work (G rows x N cols) -> workT (N rows x G cols)
@compute @workgroup_size(16, 16)
fn transposeFwd(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let x = wid.x * 16u + lid.x;
  let y = wid.y * 16u + lid.y;
  tile[lid.y * 17u + lid.x] = work[y * N + x];
  workgroupBarrier();
  workT[(wid.x * 16u + lid.y) * G + wid.y * 16u + lid.x] = tile[lid.x * 17u + lid.y];
}

// workT (N rows x G cols) -> work (G rows x N cols)
@compute @workgroup_size(16, 16)
fn transposeBack(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let x = wid.x * 16u + lid.x; // col in workT (< G)
  let y = wid.y * 16u + lid.y; // row in workT (< N)
  tile[lid.y * 17u + lid.x] = workT[y * G + x];
  workgroupBarrier();
  work[(wid.x * 16u + lid.y) * N + wid.y * 16u + lid.x] = tile[lid.x * 17u + lid.y];
}

@compute @workgroup_size(WG)
fn convolveT(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let c = wid.x; // frequency column 0..N-1, now a contiguous row of workT
  let t = lid.x;
  for (var e = t; e < N; e += WG) {
    var v = vec2f(0.0);
    if (e < G) { v = workT[c * G + e]; } // rows >= G of the padded grid are zero
    sbuf[rev(e)] = v;
  }
  workgroupBarrier();
  fft(t, 1.0);

  // Multiply by the transformed Green's function, then bit-reverse for the inverse.
  var tmp: array<vec2f, (N / WG)>;
  for (var e = t; e < N; e += WG) { tmp[e / WG] = cmul(sbuf[e], greenR[c * N + e]); }
  workgroupBarrier();
  for (var e = t; e < N; e += WG) { sbuf[rev(e)] = tmp[e / WG]; }
  workgroupBarrier();
  fft(t, -1.0);

  for (var e = t; e < G; e += WG) { workT[c * G + e] = sbuf[e]; } // only physical rows are needed
}

@compute @workgroup_size(WG)
fn rowsInverse(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let r = wid.x; // 0..G-1
  let t = lid.x;
  for (var e = t; e < N; e += WG) { sbuf[rev(e)] = work[r * N + e]; }
  workgroupBarrier();
  fft(t, -1.0);
  let norm = 1.0 / f32(N * N);
  for (var e = t; e < G; e += WG) { phiRW[r * G + e] = sbuf[e].x * norm; }
}

// ---------------- Green's function (once per grid / softening change) ----------------

// erf via Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7). WGSL has no erf.
fn erfApprox(x: f32) -> f32 {
  let t = 1.0 / (1.0 + 0.3275911 * abs(x));
  let y = 1.0 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * exp(-x * x);
  return select(-y, y, x >= 0.0);
}

@compute @workgroup_size(WG)
fn greenFill(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= N * N) { return; }
  let i = idx % N;
  let j = idx / N;
  let dx = f32(min(i, N - i)) * params.h;
  let dy = f32(min(j, N - j)) * params.h;
  let r2 = dx * dx + dy * dy;
  var g: f32;
  if (params.rs > 0.0) {
    // Long-range part (TreePM): -erf(r / 2rs) / r, unsoftened and smooth
    // (-> -1 / (rs sqrt(pi)) at r = 0). The tree supplies everything else.
    let r = sqrt(r2);
    g = select(-erfApprox(r / (2.0 * params.rs)) / r, -1.0 / (params.rs * 1.7724539), r < 1e-12);
  } else {
    g = -inverseSqrt(r2 + params.eps * params.eps); // softened 1/r
  }
  greenRW[idx] = vec2f(g, 0.0);
}

// TreePM only: divide FFT(Green) by W(k)^2, W = CIC window sinc^2(kx h/2) sinc^2(ky h/2),
// undoing the smoothing of mass assignment and force interpolation. Safe because
// the long-range Green's function is ~0 near the Nyquist frequency.
fn sinc(x: f32) -> f32 { return select(sin(x) / x, 1.0, abs(x) < 1e-6); }

@compute @workgroup_size(WG)
fn greenDeconvolve(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= N * N) { return; }
  let i = idx % N;
  let j = idx / N;
  let sx = sinc(PI * f32(min(i, N - i)) / f32(N));
  let sy = sinc(PI * f32(min(j, N - j)) / f32(N));
  let w = sx * sx * sy * sy;
  greenRW[idx] = greenRW[idx] / (w * w);
}

@compute @workgroup_size(WG)
fn greenRows(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let r = wid.x;
  let t = lid.x;
  for (var e = t; e < N; e += WG) { sbuf[rev(e)] = greenRW[r * N + e]; }
  workgroupBarrier();
  fft(t, 1.0);
  for (var e = t; e < N; e += WG) { greenRW[r * N + e] = sbuf[e]; }
}

@compute @workgroup_size(WG)
fn greenCols(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let c = wid.x;
  let t = lid.x;
  for (var e = t; e < N; e += WG) { sbuf[rev(e)] = greenRW[e * N + c]; }
  workgroupBarrier();
  fft(t, 1.0);
  for (var e = t; e < N; e += WG) { greenRW[e * N + c] = sbuf[e]; }
}

// ---------------- forces ----------------

fn phiAt(x: i32, y: i32) -> f32 {
  return phiR[u32(clamp(y, 0, i32(G) - 1)) * G + u32(clamp(x, 0, i32(G) - 1))];
}

@compute @workgroup_size(WG)
fn gradient(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= G * G) { return; }
  let x = i32(idx % G);
  let y = i32(idx / G);
  let s = params.gconst / (12.0 * params.h);
  let gx = phiAt(x - 2, y) - 8.0 * phiAt(x - 1, y) + 8.0 * phiAt(x + 1, y) - phiAt(x + 2, y);
  let gy = phiAt(x, y - 2) - 8.0 * phiAt(x, y - 1) + 8.0 * phiAt(x, y + 1) - phiAt(x, y + 2);
  forceRW[idx] = -vec2f(gx, gy) * s; // acceleration = -G grad(phi)
}

@compute @workgroup_size(WG)
fn integrate(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.count) { return; }
  let p = posRW[i];
  let c = cic(p.xy);
  let ix = i32(c.x);
  let iy = i32(c.y);
  var acc: vec2f;
  // Stay 2 cells away from the edge, where the stencil would be clamped.
  if (ix >= 2 && iy >= 2 && ix + 3 < i32(G) && iy + 3 < i32(G)) {
    let fx = c.z;
    let fy = c.w;
    let k = u32(iy) * G + u32(ix);
    acc = forceR[k] * ((1.0 - fx) * (1.0 - fy)) + forceR[k + 1u] * (fx * (1.0 - fy))
        + forceR[k + G] * ((1.0 - fx) * fy) + forceR[k + G + 1u] * (fx * fy);
  } else {
    // Outside the grid: the whole system as a point mass at the box center.
    let d = params.center - p.xy;
    let r = inverseSqrt(dot(d, d) + params.eps * params.eps);
    acc = d * (params.gconst * params.lightMass * r * r * r);
  }
  // Heavy bodies: exact softened pull (self: d = 0 -> no force).
  for (var j = 0u; j < params.heavy; j++) {
    let q = heavyR[j];
    let d = q.xy - p.xy;
    let r = inverseSqrt(dot(d, d) + params.eps * params.eps);
    acc += d * (params.gconst * q.w * r * r * r);
  }
  let vi = vel[i];
  let v = vi.xy + acc * clock.kick;
  vel[i] = vec4f(v, vi.z, vi.w);
  posRW[i] = vec4f(p.xy + v * clock.dt, p.z, p.w);
}
