// Hierarchical Hamiltonian splitting (HHS) with individual time steps.
//
// Pelupessy, Jänes & Portegies Zwart (2012), "N-body integrators with
// individual time steps from hierarchical splitting" (arXiv:1205.5668), the
// scheme of HUAYNO and of GADGET-4's hierarchical gravity mode.
//
// Every pair (i, j) gets a time step tau_ij (free-fall and fly-by times,
// explicitly time-symmetrized). To advance a set S by dt:
//   - split S into slow bodies (every tau_ij within S >= dt) and fast ones;
//   - kick every interaction involving a slow body by dt/2 (slow-slow and
//     slow-fast, applied to both bodies of the pair: momentum is exact);
//   - drift the slow bodies by dt, and advance the fast set by two recursive
//     half steps (where it splits again);
//   - kick again by dt/2.
// With no fast bodies this is the ordinary kick-drift-kick leapfrog. Nothing
// distinguishes "heavy" bodies: who is fast follows from the pairs alone.
//
// This is the reference implementation: direct O(n^2) pair sums, templated on
// the floating point type, freestanding (no libc) so it can also be compiled
// to WebAssembly.
#pragma once

namespace hhs {

typedef unsigned int uint;

template <typename Real>
struct Bodies {
    uint n;
    Real *x, *y, *z, *vx, *vy, *vz, *m;
};

template <typename Real>
struct Params {
    Real G = 1;
    Real eps2 = 0;      // Plummer softening squared
    Real eta = 0.01;    // time step accuracy (0.01: error flat over 10^4 eccentric orbits; 0.03, HUAYNO's default, slowly drifts)
    uint maxDepth = 40; // deepest level (dt / 2^maxDepth); deeper pairs stay at this level
};

struct Stats {
    double kicks = 0;      // pair force evaluations
    double steps = 0;      // pair time step evaluations
    uint deepest = 0;      // deepest level reached
};

template <typename Real>
static inline Real sqrt_(Real v) { return __builtin_sqrt(v); }

// Time step of pair (i, j), time-symmetrized (HUAYNO's form): the free-fall
// time sqrt(r^3 / G(mi+mj)) and the fly-by time r / |v_ij|, each divided by
// (1 - dtau/2), where dtau is the rate of change of that time scale along the
// relative motion: approaching pairs get shorter steps, receding ones longer.
template <typename Real>
static Real pairStep(const Bodies<Real>& b, const Params<Real>& p, uint i, uint j) {
    const Real dx = b.x[j] - b.x[i], dy = b.y[j] - b.y[i], dz = b.z[j] - b.z[i];
    const Real dvx = b.vx[j] - b.vx[i], dvy = b.vy[j] - b.vy[i], dvz = b.vz[j] - b.vz[i];
    const Real r2 = dx * dx + dy * dy + dz * dz + p.eps2;
    const Real r = sqrt_(r2);
    const Real mu = p.G * (b.m[i] + b.m[j]);
    const Real vdotr2 = (dvx * dx + dvy * dy + dvz * dz) / r2;
    Real step = 1e300;
    if (mu > 0) {
        Real tau = p.eta * sqrt_(r2 * r / mu) / sqrt_(Real(2));
        Real dtau = Real(1.5) * vdotr2 * tau;
        if (dtau > 1) dtau = 1;
        tau /= (1 - dtau / 2);
        if (tau < step) step = tau;
    }
    const Real dv2 = dvx * dvx + dvy * dvy + dvz * dvz;
    if (dv2 > 0) {
        Real tau = p.eta * r / sqrt_(dv2);
        Real dtau = tau * vdotr2 * (1 + mu / (dv2 * r));
        if (dtau > 1) dtau = 1;
        tau /= (1 - dtau / 2);
        if (tau < step) step = tau;
    }
    return step;
}

template <typename Real>
static inline void kickPair(Bodies<Real>& b, const Params<Real>& p, uint i, uint j, Real dt) {
    const Real dx = b.x[j] - b.x[i], dy = b.y[j] - b.y[i], dz = b.z[j] - b.z[i];
    const Real r2 = dx * dx + dy * dy + dz * dz + p.eps2;
    const Real inv3 = 1 / (r2 * sqrt_(r2));
    const Real s = p.G * dt * inv3;
    const Real si = s * b.m[j], sj = s * b.m[i];
    b.vx[i] += dx * si; b.vy[i] += dy * si; b.vz[i] += dz * si;
    b.vx[j] -= dx * sj; b.vy[j] -= dy * sj; b.vz[j] -= dz * sj;
}

// Each level keeps a slow and a fast list (2 * its size) above its parent's.
inline unsigned long scratchSize(uint n, uint maxDepth) { return (unsigned long)n * (2ul * maxDepth + 3); }

template <typename Real>
class Integrator {
public:
    // scratch: room for index lists, scratchSize(n, maxDepth) uints; tau: n Reals.
    Integrator(Bodies<Real>& bodies, const Params<Real>& params, uint* scratch, Real* tau)
        : b(bodies), p(params), scratch(scratch), tau(tau) {}

    Stats stats;

    // Advance all bodies by dt.
    void step(Real dt) {
        uint* all = scratch;
        for (uint i = 0; i < b.n; i++) all[i] = i;
        evolve(all, b.n, dt, 0, scratch + b.n);
    }

private:
    Bodies<Real>& b;
    const Params<Real>& p;
    uint* scratch;
    Real* tau;

    // Kick every pair in `set` (length n) by dt.
    void kickAll(const uint* set, uint n, Real dt) {
        for (uint a = 0; a < n; a++)
            for (uint c = a + 1; c < n; c++) kickPair(b, p, set[a], set[c], dt);
        stats.kicks += 0.5 * double(n) * (n - 1);
    }

    // Kick slow-slow and slow-fast pairs by dt.
    void kickSlow(const uint* slow, uint ns, const uint* fast, uint nf, Real dt) {
        kickAll(slow, ns, dt);
        for (uint a = 0; a < ns; a++)
            for (uint c = 0; c < nf; c++) kickPair(b, p, slow[a], fast[c], dt);
        stats.kicks += double(ns) * nf;
    }

    void drift(const uint* set, uint n, Real dt) {
        for (uint a = 0; a < n; a++) {
            const uint i = set[a];
            b.x[i] += b.vx[i] * dt; b.y[i] += b.vy[i] * dt; b.z[i] += b.vz[i] * dt;
        }
    }

    // set: n indices; free: scratch above the caller's lists.
    void evolve(uint* set, uint n, Real dt, uint depth, uint* free) {
        if (n == 0) return;
        if (depth > stats.deepest) stats.deepest = depth;
        if (n == 1) { // a lone body just drifts
            drift(set, 1, dt);
            return;
        }
        // Each body's step: the shortest pair step within this set.
        for (uint a = 0; a < n; a++) tau[set[a]] = Real(1e300);
        for (uint a = 0; a < n; a++)
            for (uint c = a + 1; c < n; c++) {
                const Real t = pairStep(b, p, set[a], set[c]);
                if (t < tau[set[a]]) tau[set[a]] = t;
                if (t < tau[set[c]]) tau[set[c]] = t;
            }
        stats.steps += 0.5 * double(n) * (n - 1);

        // Split into slow and fast (stable order).
        uint* slow = free;
        uint* fast = free + n;
        uint ns = 0, nf = 0;
        const bool canSplit = depth < p.maxDepth;
        for (uint a = 0; a < n; a++) {
            if (canSplit && tau[set[a]] < dt) fast[nf++] = set[a];
            else slow[ns++] = set[a];
        }
        if (nf == 0) { // ordinary leapfrog
            kickAll(set, n, dt / 2);
            drift(set, n, dt);
            kickAll(set, n, dt / 2);
            return;
        }
        // The fast set's lists go above both lists of this level.
        uint* below = free + 2 * n;
        kickSlow(slow, ns, fast, nf, dt / 2);
        drift(slow, ns, dt);
        evolve(fast, nf, dt / 2, depth + 1, below);
        evolve(fast, nf, dt / 2, depth + 1, below);
        kickSlow(slow, ns, fast, nf, dt / 2);
    }
};

// Fixed-step kick-drift-kick leapfrog over all pairs (what the pages do today), for comparison.
template <typename Real>
void leapfrog(Bodies<Real>& b, const Params<Real>& p, Real dt, Stats& stats) {
    for (uint i = 0; i < b.n; i++)
        for (uint j = i + 1; j < b.n; j++) kickPair(b, p, i, j, dt / 2);
    for (uint i = 0; i < b.n; i++) { b.x[i] += b.vx[i] * dt; b.y[i] += b.vy[i] * dt; b.z[i] += b.vz[i] * dt; }
    for (uint i = 0; i < b.n; i++)
        for (uint j = i + 1; j < b.n; j++) kickPair(b, p, i, j, dt / 2);
    stats.kicks += double(b.n) * (b.n - 1);
}

} // namespace hhs
