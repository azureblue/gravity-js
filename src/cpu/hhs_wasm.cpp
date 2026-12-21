// The hierarchical integrator (src/integrator/hhs.hpp, tree.hpp) as a
// WebAssembly module, freestanding (see Makefile).
//
// Memory, after the module's static data:
//   x y z vx vy vz m w   capacity floats each (w: the body type, carried along;
//                        the integrator never reorders bodies)
//   r                    capacity doubles: radii of planets, stars and black holes (0: none),
//                        written by JS (radii()) for the per-body softening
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

// ---------- Threads (hhs_threads.wasm: shared memory, -matomics) ----------
// The integrator runs on one worker; its tree walks (hhs::parallel) are split
// across helper workers. Helpers block in helper_loop() on `gen`; run() bumps
// it, everyone (the caller too) takes jobs from an atomic counter, and the
// caller waits until every helper has finished the round. Everything here is
// in the shared linear memory, so all instances see it.
#ifdef HHS_THREADS
struct Pool {
    int gen;          // bumped per round (helpers wait on it)
    int ready;        // helpers that entered helper_loop
    int done;         // helpers finished with the current round
    int helpers;      // helper count (threads - 1)
    unsigned next;    // next job
    unsigned jobs;
    void (*fn)(void*, unsigned, unsigned);
    void* ctx;
};
static Pool pool;

static inline int aload(int* p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
static inline void wait32(int* p, int expected) { __builtin_wasm_memory_atomic_wait32(p, expected, -1); }
static inline void notifyAll(int* p) { __builtin_wasm_memory_atomic_notify(p, 0xffffffffu); }

static void work(unsigned thread) {
    for (unsigned j; (j = __atomic_fetch_add(&pool.next, 1u, __ATOMIC_SEQ_CST)) < pool.jobs;) pool.fn(pool.ctx, j, thread);
}

static void runParallel(unsigned jobs, void (*fn)(void*, unsigned, unsigned), void* ctx) {
    int r; // all helpers must be waiting in their loop before the first round
    while ((r = aload(&pool.ready)) < pool.helpers) wait32(&pool.ready, r);
    pool.fn = fn; pool.ctx = ctx; pool.jobs = jobs;
    __atomic_store_n(&pool.next, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&pool.done, 0, __ATOMIC_SEQ_CST);
    __atomic_fetch_add(&pool.gen, 1, __ATOMIC_SEQ_CST);
    notifyAll(&pool.gen);
    work(0);
    int d;
    while ((d = aload(&pool.done)) < pool.helpers) wait32(&pool.done, d);
}

// Helper `thread` (1..threads-1): never returns (the worker is terminated).
extern "C" void helper_loop(unsigned thread) {
    int seen = aload(&pool.gen);
    __atomic_fetch_add(&pool.ready, 1, __ATOMIC_SEQ_CST);
    notifyAll(&pool.ready);
    for (;;) {
        int g;
        while ((g = aload(&pool.gen)) == seen) wait32(&pool.gen, seen);
        seen = g;
        work(thread);
        __atomic_fetch_add(&pool.done, 1, __ATOMIC_SEQ_CST);
        notifyAll(&pool.done);
    }
}

// Call before starting `threads - 1` helpers (and with no round running).
extern "C" void set_threads(unsigned threads) {
    pool.helpers = threads > 1 ? int(threads - 1) : 0;
    __atomic_store_n(&pool.ready, 0, __ATOMIC_SEQ_CST);
    hhs::parallel.threads = threads;
    hhs::parallel.run = threads > 1 ? runParallel : nullptr;
}

// Per-thread stacks, below the arena (which grows at the end of memory).
static const unsigned long STACK = 256ul * 1024;
static const unsigned MAX_THREADS = 64;
static char* stacks;
extern "C" unsigned long stack_top(unsigned thread) { return (unsigned long)stacks + (thread + 1) * STACK; }
#endif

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
    B.r = carve<double>(at, capacity);
    IO = carve<float>(at, 8ul * capacity);
#ifdef HHS_THREADS
    stacks = (char*)at; // helper stacks (thread 0, the integrator's worker, keeps the module's own)
    at += MAX_THREADS * STACK;
#endif
    B.n = 0;
    A.base = (char*)at;
    A.used = 0;
    A.grow = growArena;
    A.size = 0;
    growArena(A, 1ul << 20); // start with 1 MiB of arena (the memory now covers the arrays too)
    for (uint i = 0; i < capacity; i++) B.r[i] = 0;
    return IO;
}

extern "C" void set_params(double G, double eps2, double eta, double theta, uint maxDepth, uint treeMin, uint groupSize, uint leafSize,
                           double energyAcc, double bodySoft) {
    P.G = G; P.eps2 = eps2; P.eta = eta; P.theta = theta; P.energyAcc = energyAcc; P.bodySoft = bodySoft;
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
    P.energyScale = 0; // a new system: the energy budget's scale is taken again at the next step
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

// The radii array (capacity doubles): JS writes the radii of bodies it loads or adds.
extern "C" double* radii() { return B.r; }

// Total energy (kinetic + Plummer-softened potential), direct sums in double:
// O(n^2), for small systems.
extern "C" double energy(double G, double eps2) {
    double kin = 0, pot = 0;
    for (uint i = 0; i < B.n; i++) {
        kin += 0.5 * B.m[i] * (B.vx[i] * B.vx[i] + B.vy[i] * B.vy[i] + B.vz[i] * B.vz[i]);
        double p = 0;
        for (uint j = i + 1; j < B.n; j++) {
            const double dx = B.x[j] - B.x[i], dy = B.y[j] - B.y[i], dz = B.z[j] - B.z[i];
            p += B.m[j] / __builtin_sqrt(dx * dx + dy * dy + dz * dz + hhs::pairEps2(P, B.r[i], B.r[j])); // P.eps2 = eps2 (set_params)
        }
        pot -= G * B.m[i] * p;
    }
    return kin + pot;
}

// Advances all bodies by `steps` steps of dt. Returns stats: interactions,
// deepest level, fast bodies (summed over level steps), arena bytes in use at most.
extern "C" float* step(double dt, uint steps) {
    hhs::Integrator<Real, Force> integ(B, P, A);
    P.energyScale = integ.budgetScale(); // kept until bodies are loaded or added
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
