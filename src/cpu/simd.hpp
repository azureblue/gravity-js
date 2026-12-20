// SIMD helpers shared by the CPU kernels (freestanding: no wasm_simd128.h, so
// clang vector extensions; operators map to f32x4 instructions).
#pragma once

typedef unsigned int uint;
typedef float f32x4 __attribute__((vector_size(16)));

static inline f32x4 splat(float v) { return (f32x4){v, v, v, v}; }
typedef float f32x4u __attribute__((vector_size(16), aligned(4))); // unaligned access
typedef uint u32x4 __attribute__((vector_size(16)));

static inline f32x4 load(const float* p) { return *(const f32x4*)p; } // p is 16-byte aligned
static inline f32x4 loadu(const float* p) { return *(const f32x4u*)p; }
static inline void storeu(float* p, f32x4 v) { *(f32x4u*)p = v; }
static inline float hsum(f32x4 v) { return (v[0] + v[1]) + (v[2] + v[3]); }

// Adds the softened pull of `padded` sources (x/y/z/m arrays, 16-byte aligned,
// padded to a multiple of 4 with m = 0) on two targets: a0 += sum m d / (r^2 + eps2)^1.5.
// Every source load serves both targets. Self-interaction adds 0 (d = 0).
static inline void pull2(const float* xs, const float* ys, const float* zs, const float* ms, uint padded,
                         const float* p0, const float* p1, float eps2, float* a0, float* a1) {
    const f32x4 soft = splat(eps2);
    const f32x4 x0 = splat(p0[0]), y0 = splat(p0[1]), z0 = splat(p0[2]);
    const f32x4 x1 = splat(p1[0]), y1 = splat(p1[1]), z1 = splat(p1[2]);
    f32x4 ax0 = splat(0.0f), ay0 = ax0, az0 = ax0;
    f32x4 ax1 = ax0, ay1 = ax0, az1 = ax0;
    for (uint j = 0; j < padded; j += 4) {
        const f32x4 xj = load(xs + j), yj = load(ys + j), zj = load(zs + j), mj = load(ms + j);
        const f32x4 dx0 = xj - x0, dy0 = yj - y0, dz0 = zj - z0;
        const f32x4 dx1 = xj - x1, dy1 = yj - y1, dz1 = zj - z1;
        // m / r^3 as one divide: sqrt + mul + div instead of div + sqrt + 4 muls.
        const f32x4 r0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0 + soft;
        const f32x4 r1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1 + soft;
        const f32x4 s0 = mj / (r0 * __builtin_wasm_sqrt_f32x4(r0));
        const f32x4 s1 = mj / (r1 * __builtin_wasm_sqrt_f32x4(r1));
        ax0 += dx0 * s0; ay0 += dy0 * s0; az0 += dz0 * s0;
        ax1 += dx1 * s1; ay1 += dy1 * s1; az1 += dz1 * s1;
    }
    a0[0] += hsum(ax0); a0[1] += hsum(ay0); a0[2] += hsum(az0);
    a1[0] += hsum(ax1); a1[1] += hsum(ay1); a1[2] += hsum(az1);
}
