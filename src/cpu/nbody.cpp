// All-pairs gravity on the CPU: one step for a slice of bodies against all n.
// Freestanding C++ compiled to wasm32 + SIMD128 (see Makefile); each Web
// Worker runs one instance on its own slice (src/cpu/worker.js).
//
// Same physics as the GPU all-pairs page: Plummer softening, G * m_j * d / (r^2 + eps^2)^1.5,
// symplectic Euler (kick, then drift).

#include "simd.hpp"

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

    const float kick = G * dt;

    // Two target bodies per pass over the sources: every source load is used twice.
    for (uint k = 0; k < count; k += 2) {
        const uint i0 = first + k;
        const uint i1 = (k + 1 < count) ? i0 + 1 : i0;
        const float p0[3] = {xs[i0], ys[i0], zs[i0]}, p1[3] = {xs[i1], ys[i1], zs[i1]};
        float acc[2][3] = {{0, 0, 0}, {0, 0, 0}};
        pull2(xs, ys, zs, ms, padded, p0, p1, eps2, acc[0], acc[1]);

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
