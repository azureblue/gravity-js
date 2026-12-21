// Hierarchical Hamiltonian splitting (HHS) with individual time steps.
//
// Pelupessy, Jänes & Portegies Zwart (2012), "N-body integrators with
// individual time steps from hierarchical splitting" (arXiv:1205.5668), the
// scheme of HUAYNO and of GADGET-4's hierarchical gravity mode.
//
// Every pair (i, j) has a time step tau_ij (hhs_core.hpp). To advance a set S
// by dt:
//   - split S into fast bodies (some pair within S faster than dt) and slow ones;
//   - kick by dt/2: slow bodies with the forces of all of S, fast bodies with
//     the forces of the slow bodies only (all of S minus the fast set);
//   - drift the slow bodies by dt and advance the fast set by two recursive half
//     steps (where it splits again, and its own interactions are integrated);
//   - kick again by dt/2 with the forces at the new positions.
// With no fast bodies this is the ordinary kick-drift-kick leapfrog. Nothing
// distinguishes "heavy" bodies: who is fast follows from the pairs alone.
//
// Forces within a set come from direct sums (small sets) or a Barnes–Hut tree
// over just that set (tree.hpp). With direct sums the kicks are pairwise
// symmetric, so momentum is exact. End-of-step forces are reused as the next
// step's start forces. Freestanding C++, float or double; memory from an Arena.
#pragma once
#include "hhs_core.hpp"
#include "tree.hpp"

namespace hhs {

template <typename Real>
class Integrator {
public:
    Integrator(Bodies<Real>& bodies, const Params<Real>& params, Arena& arena) : b(bodies), p(params), a(arena) {}

    Stats stats;

    // Advance all bodies by `count` steps of dt.
    void step(Real dt, uint count = 1) {
        const unsigned long mark = a.mark();
        uint* all = a.alloc<uint>(b.n);
        for (uint i = 0; i < b.n; i++) all[i] = i;
        evolve(all, b.n, dt, count, 0);
        a.release(mark);
    }

private:
    Bodies<Real>& b;
    const Params<Real>& p;
    Arena& a;

    // Accelerations of the members of `set` from the other members, and each
    // member's shortest pair step, in set order. Steps are only needed below
    // tauNeed (the level's dt; 0: not at all); larger ones may be approximate.
    void compute(const uint* set, uint n, Real* ax, Real* ay, Real* az, Real* tau, Real tauNeed) {
        if (n >= p.treeMin) {
            stats.interactions += Tree<Real>::compute(b, p, set, n, p.theta, p.leafSize, a, ax, ay, az, tau, tauNeed);
            return;
        }
        for (uint k = 0; k < n; k++) { ax[k] = ay[k] = az[k] = 0; tau[k] = Real(1e300); }
        for (uint k = 0; k < n; k++) {
            const uint i = set[k];
            for (uint l = k + 1; l < n; l++) {
                const uint j = set[l];
                const Real dx = b.x[j] - b.x[i], dy = b.y[j] - b.y[i], dz = b.z[j] - b.z[i];
                const Real r2 = dx * dx + dy * dy + dz * dz + p.eps2;
                const Real inv3 = 1 / (r2 * sqrt_(r2));
                const Real si = p.G * b.m[j] * inv3, sj = p.G * b.m[i] * inv3;
                ax[k] += dx * si; ay[k] += dy * si; az[k] += dz * si;
                ax[l] -= dx * sj; ay[l] -= dy * sj; az[l] -= dz * sj;
                const Real t = pairStep(b, p, i, j);
                if (t < tau[k]) tau[k] = t;
                if (t < tau[l]) tau[l] = t;
            }
        }
        stats.interactions += double(n) * (n - 1);
    }

    // Kick: every member with its set acceleration, minus (for fast members)
    // the acceleration from the fast set itself.
    void kick(const uint* set, uint n, const Real* ax, const Real* ay, const Real* az,
              const uint* fast, const uint* fpos, uint nf, const Real* fx, const Real* fy, const Real* fz, Real dt) {
        for (uint k = 0; k < n; k++) {
            const uint i = set[k];
            b.vx[i] += ax[k] * dt; b.vy[i] += ay[k] * dt; b.vz[i] += az[k] * dt;
        }
        for (uint f = 0; f < nf; f++) {
            const uint i = fast[f];
            b.vx[i] -= fx[f] * dt; b.vy[i] -= fy[f] * dt; b.vz[i] -= fz[f] * dt;
        }
        (void)fpos;
    }

    void evolve(const uint* set, uint n, Real dt, uint steps, uint depth) {
        if (n == 0) return;
        if (depth > stats.deepest) stats.deepest = depth;
        if (n == 1) { // a lone body just drifts
            const uint i = set[0];
            b.x[i] += b.vx[i] * dt * steps; b.y[i] += b.vy[i] * dt * steps; b.z[i] += b.vz[i] * dt * steps;
            return;
        }
        const unsigned long mark = a.mark();
        Real *ax = a.alloc<Real>(n), *ay = a.alloc<Real>(n), *az = a.alloc<Real>(n), *tau = a.alloc<Real>(n);
        uint *fast = a.alloc<uint>(n), *fpos = a.alloc<uint>(n);
        unsigned char* isFast = a.alloc<unsigned char>(n);
        Real *fx = a.alloc<Real>(n), *fy = a.alloc<Real>(n), *fz = a.alloc<Real>(n), *ftau = a.alloc<Real>(n);

        compute(set, n, ax, ay, az, tau, dt);
        for (uint s = 0; s < steps; s++) {
            // Split by the steps at the start of this step.
            uint nf = 0;
            const bool canSplit = depth < p.maxDepth;
            for (uint k = 0; k < n; k++) {
                isFast[k] = canSplit && tau[k] < dt;
                if (isFast[k]) { fast[nf] = set[k]; fpos[nf] = k; nf++; }
            }
            stats.fastBodies += nf;
            if (nf > 0) compute(fast, nf, fx, fy, fz, ftau, 0);
            kick(set, n, ax, ay, az, fast, fpos, nf, fx, fy, fz, dt / 2);
            for (uint k = 0; k < n; k++) {
                if (isFast[k]) continue;
                const uint i = set[k];
                b.x[i] += b.vx[i] * dt; b.y[i] += b.vy[i] * dt; b.z[i] += b.vz[i] * dt;
            }
            if (nf > 0) evolve(fast, nf, dt / 2, 2, depth + 1);
            compute(set, n, ax, ay, az, tau, dt); // reused by the next step
            if (nf > 0) compute(fast, nf, fx, fy, fz, ftau, 0);
            kick(set, n, ax, ay, az, fast, fpos, nf, fx, fy, fz, dt / 2);
        }
        a.release(mark);
    }
};

// Fixed-step kick-drift-kick leapfrog over all bodies (what the pages do today),
// direct sums or tree, with force reuse; for comparison.
template <typename Real>
void leapfrog(Bodies<Real>& b, const Params<Real>& p, Real dt, uint steps, Arena& a, Stats& stats, bool tree = false) {
    const unsigned long mark = a.mark();
    uint* all = a.alloc<uint>(b.n);
    Real *ax = a.alloc<Real>(b.n), *ay = a.alloc<Real>(b.n), *az = a.alloc<Real>(b.n), *tau = a.alloc<Real>(b.n);
    for (uint i = 0; i < b.n; i++) all[i] = i;
    auto forces = [&] {
        if (tree) { stats.interactions += Tree<Real>::compute(b, p, all, b.n, p.theta, p.leafSize, a, ax, ay, az, tau, 0); return; }
        for (uint i = 0; i < b.n; i++) ax[i] = ay[i] = az[i] = 0;
        for (uint i = 0; i < b.n; i++)
            for (uint j = i + 1; j < b.n; j++) {
                const Real dx = b.x[j] - b.x[i], dy = b.y[j] - b.y[i], dz = b.z[j] - b.z[i];
                const Real r2 = dx * dx + dy * dy + dz * dz + p.eps2, inv3 = 1 / (r2 * sqrt_(r2));
                ax[i] += dx * p.G * b.m[j] * inv3; ay[i] += dy * p.G * b.m[j] * inv3; az[i] += dz * p.G * b.m[j] * inv3;
                ax[j] -= dx * p.G * b.m[i] * inv3; ay[j] -= dy * p.G * b.m[i] * inv3; az[j] -= dz * p.G * b.m[i] * inv3;
            }
        stats.interactions += double(b.n) * (b.n - 1);
    };
    forces();
    for (uint s = 0; s < steps; s++) {
        for (uint i = 0; i < b.n; i++) { b.vx[i] += ax[i] * dt / 2; b.vy[i] += ay[i] * dt / 2; b.vz[i] += az[i] * dt / 2; }
        for (uint i = 0; i < b.n; i++) { b.x[i] += b.vx[i] * dt; b.y[i] += b.vy[i] * dt; b.z[i] += b.vz[i] * dt; }
        forces();
        for (uint i = 0; i < b.n; i++) { b.vx[i] += ax[i] * dt / 2; b.vy[i] += ay[i] * dt / 2; b.vz[i] += az[i] * dt / 2; }
    }
    a.release(mark);
}

} // namespace hhs
