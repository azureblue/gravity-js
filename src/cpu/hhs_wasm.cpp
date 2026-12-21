// The hierarchical integrator (src/integrator/hhs.hpp, tree.hpp) as a
// WebAssembly module, freestanding (see Makefile).
//
// Memory, after the module's static data:
//   x y z vx vy vz m w   capacity floats each (w: the body type, carried along;
//                        the integrator never reorders bodies)
//   io                   2 x capacity x 4 floats: AoS positions (x, y, z, m)
//                        and velocities (vx, vy, vz, type) in and out
//   arena                the integrator's scratch memory, last, grown on demand
// The memory grows when the arena needs more: JS must re-create views after
// every call that can allocate (step).
#include "../integrator/hhs.hpp"

// Positions and velocities in double (bodies far from the origin, many tiny
// kicks at deep levels); forces in Force (trees; direct sums run in double).
typedef double Real;
#ifndef FORCE
#define FORCE float
#endif
typedef FORCE Force;
typedef unsigned int uint;

extern "C" unsigned char __heap_base;

static hhs::Bodies<Real> B;
static hhs::Params<Real> P;
static hhs::Arena A;
static double* W;
static float* IO;
static uint capacity_;
static float statsOut[4];

static inline unsigned long align16(unsigned long v) { return (v + 15ul) & ~15ul; }

// The arena is the last region of memory: grow the memory to extend it.
static bool growArena(hhs::Arena& a, unsigned long needed) {
    const unsigned long end = (unsigned long)a.base + needed;
    const unsigned long have = __builtin_wasm_memory_size(0) * 65536ul;
    if (end > have) {
        const unsigned long pages = (end - have + 65535ul) / 65536ul + 16; // a little headroom
        if (__builtin_wasm_memory_grow(0, pages) == (unsigned long)-1) return false;
    }
    a.size = __builtin_wasm_memory_size(0) * 65536ul - (unsigned long)a.base;
    return a.size >= needed;
}

template <typename T>
static T* carve(unsigned long& at, unsigned long count) {
    T* p = (T*)at;
    at = align16(at + count * sizeof(T));
    return p;
}

// Lays out the arrays for `capacity` bodies (forgets any bodies). Returns the io pointer.
extern "C" float* setup(uint capacity) {
    capacity_ = capacity;
    unsigned long at = align16((unsigned long)&__heap_base);
    B.x = carve<double>(at, capacity); B.y = carve<double>(at, capacity); B.z = carve<double>(at, capacity);
    B.vx = carve<double>(at, capacity); B.vy = carve<double>(at, capacity); B.vz = carve<double>(at, capacity);
    B.m = carve<double>(at, capacity); W = carve<double>(at, capacity);
    IO = carve<float>(at, 8ul * capacity);
    B.n = 0;
    A.base = (char*)at;
    A.used = 0;
    A.grow = growArena;
    A.size = 0;
    growArena(A, 1ul << 20); // start with 1 MiB of arena
    return IO;
}

extern "C" void set_params(double G, double eps2, double eta, double theta, uint maxDepth, uint treeMin, uint groupSize, uint leafSize) {
    P.G = G; P.eps2 = eps2; P.eta = eta; P.theta = theta;
    P.maxDepth = maxDepth; P.treeMin = treeMin; P.groupSize = groupSize; P.leafSize = leafSize;
}

// Copies n bodies from io (AoS: positions then velocities) into the arrays at [first, first + n).
extern "C" void load(uint first, uint n) {
    const float* pos = IO;
    const float* vel = IO + 4ul * capacity_;
    for (uint k = 0; k < n; k++) {
        const uint i = first + k;
        B.x[i] = pos[4 * k]; B.y[i] = pos[4 * k + 1]; B.z[i] = pos[4 * k + 2]; B.m[i] = pos[4 * k + 3];
        B.vx[i] = vel[4 * k]; B.vy[i] = vel[4 * k + 1]; B.vz[i] = vel[4 * k + 2]; W[i] = vel[4 * k + 3];
    }
    if (first + n > B.n) B.n = first + n;
}

// Copies all bodies to io (AoS: positions then velocities), for drawing.
extern "C" void store() {
    float* pos = IO;
    float* vel = IO + 4ul * capacity_;
    for (uint i = 0; i < B.n; i++) {
        pos[4 * i] = float(B.x[i]); pos[4 * i + 1] = float(B.y[i]); pos[4 * i + 2] = float(B.z[i]); pos[4 * i + 3] = float(B.m[i]);
        vel[4 * i] = float(B.vx[i]); vel[4 * i + 1] = float(B.vy[i]); vel[4 * i + 2] = float(B.vz[i]); vel[4 * i + 3] = float(W[i]);
    }
}

extern "C" uint count() { return B.n; }

// Total energy (kinetic + Plummer-softened potential), direct sums in double:
// O(n^2), for small systems.
extern "C" double energy(double G, double eps2) {
    double kin = 0, pot = 0;
    for (uint i = 0; i < B.n; i++) {
        kin += 0.5 * B.m[i] * (B.vx[i] * B.vx[i] + B.vy[i] * B.vy[i] + B.vz[i] * B.vz[i]);
        double p = 0;
        for (uint j = i + 1; j < B.n; j++) {
            const double dx = B.x[j] - B.x[i], dy = B.y[j] - B.y[i], dz = B.z[j] - B.z[i];
            p += B.m[j] / __builtin_sqrt(dx * dx + dy * dy + dz * dz + eps2);
        }
        pot -= G * B.m[i] * p;
    }
    return kin + pot;
}

// Advances all bodies by `steps` steps of dt. Returns stats: interactions,
// deepest level, fast bodies (summed over level steps), arena bytes in use at most.
extern "C" float* step(double dt, uint steps) {
    hhs::Integrator<Real, Force> integ(B, P, A);
    integ.step(dt, steps);
    statsOut[0] = (float)integ.stats.interactions;
    statsOut[1] = (float)integ.stats.deepest;
    statsOut[2] = (float)integ.stats.fastBodies;
    statsOut[3] = (float)A.size;
    return statsOut;
}

// Fixed-step tree leapfrog over all bodies (the old integrator), for comparison.
extern "C" float* leapfrog(double dt, uint steps) {
    hhs::Integrator<Real, Force> integ(B, P, A);
    integ.fixedSteps(dt, steps, true);
    statsOut[0] = (float)integ.stats.interactions;
    statsOut[1] = 0;
    statsOut[2] = 0;
    statsOut[3] = (float)A.size;
    return statsOut;
}
