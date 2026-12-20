// All-pairs gravity on the CPU: one step for a slice of bodies against all n.
// Freestanding C++ compiled to wasm32 + SIMD128 (see Makefile); each Web
// Worker runs one instance on its own slice (src/cpu/worker.js).
//
// Same physics as the GPU all-pairs page: Plummer softening, G * m_j * d / (r^2 + eps^2)^1.5,
// symplectic Euler (kick, then drift).

// SIMD via clang vector extensions (no wasm_simd128.h in a freestanding
// toolchain): operators map to f32x4 instructions, sqrt to a wasm builtin.
typedef unsigned int uint;
typedef float f32x4 __attribute__((vector_size(16)));

static inline f32x4 splat(float v) { return (f32x4){v, v, v, v}; }
static inline f32x4 load(const float* p) { return *(const f32x4*)p; } // p is 16-byte aligned
static inline float hsum(f32x4 v) { return (v[0] + v[1]) + (v[2] + v[3]); }

// Memory (laid out by the worker, 16-byte aligned):
//   pos : n bodies as (x, y, z, m), read
//   vel : the slice's count bodies as (vx, vy, vz, w), updated in place
//   out : the slice's new positions (x, y, z, m)
//   soa : scratch, 4 arrays of padded(n) floats: x[], y[], z[], m[]
extern "C" void step(const float* pos, uint n, uint first, uint count,
                     float* vel, float* out, float* soa,
                     float dt, float G, float eps2) {
    // Structure of arrays, padded to a multiple of 4 with massless bodies at
    // the origin (they add nothing: m = 0, and r^2 >= eps2 > 0).
    const uint padded = (n + 3u) & ~3u;
    float* xs = soa;
    float* ys = soa + padded;
    float* zs = soa + 2 * padded;
    float* ms = soa + 3 * padded;
    for (uint j = 0; j < padded; j++) {
        const bool real = j < n;
        xs[j] = real ? pos[4 * j] : 0.0f;
        ys[j] = real ? pos[4 * j + 1] : 0.0f;
        zs[j] = real ? pos[4 * j + 2] : 0.0f;
        ms[j] = real ? pos[4 * j + 3] : 0.0f;
    }

    const f32x4 soft = splat(eps2);
    const float kick = G * dt;

    // Two target bodies per pass over the sources: every source load is used twice.
    for (uint k = 0; k < count; k += 2) {
        const uint i0 = first + k;
        const uint i1 = (k + 1 < count) ? i0 + 1 : i0;
        const f32x4 x0 = splat(xs[i0]), y0 = splat(ys[i0]), z0 = splat(zs[i0]);
        const f32x4 x1 = splat(xs[i1]), y1 = splat(ys[i1]), z1 = splat(zs[i1]);
        f32x4 ax0 = splat(0.0f), ay0 = ax0, az0 = ax0;
        f32x4 ax1 = ax0, ay1 = ax0, az1 = ax0;

        for (uint j = 0; j < padded; j += 4) {
            const f32x4 xj = load(xs + j), yj = load(ys + j), zj = load(zs + j), mj = load(ms + j);
            // Self-interaction: d = 0, so it adds 0.
            const f32x4 dx0 = xj - x0, dy0 = yj - y0, dz0 = zj - z0;
            const f32x4 dx1 = xj - x1, dy1 = yj - y1, dz1 = zj - z1;
            const f32x4 inv0 = 1.0f / __builtin_wasm_sqrt_f32x4(dx0 * dx0 + dy0 * dy0 + dz0 * dz0 + soft);
            const f32x4 inv1 = 1.0f / __builtin_wasm_sqrt_f32x4(dx1 * dx1 + dy1 * dy1 + dz1 * dz1 + soft);
            const f32x4 s0 = mj * inv0 * inv0 * inv0;
            const f32x4 s1 = mj * inv1 * inv1 * inv1;
            ax0 += dx0 * s0; ay0 += dy0 * s0; az0 += dz0 * s0;
            ax1 += dx1 * s1; ay1 += dy1 * s1; az1 += dz1 * s1;
        }

        const float acc[2][3] = {{hsum(ax0), hsum(ay0), hsum(az0)}, {hsum(ax1), hsum(ay1), hsum(az1)}};
        for (uint b = 0; b < 2 && k + b < count; b++) {
            float* v = vel + 4 * (k + b);
            float* o = out + 4 * (k + b);
            const float* p = pos + 4 * (first + k + b);
            for (uint c = 0; c < 3; c++) {
                v[c] += acc[b][c] * kick;
                o[c] = p[c] + v[c] * dt;
            }
            o[3] = p[3];
        }
    }
}
