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
// over just that set (tree.hpp). End-of-step forces are reused as the next
// step's start forces. Freestanding C++; positions/velocities and forces can
// have different precision (Integrator<State, Force>); memory from an Arena.
#pragma once
#include "hhs_core.hpp"
#include "tree.hpp"

namespace hhs {

// State: precision of positions and velocities; Force: precision of forces and
// pair steps. Each level gathers its set into Force-precision arrays relative
// to the set's first member (positions and velocities), so a close pair has
// full Force precision in its separation however far it is from the origin;
// kicks add the accelerations to State-precision velocities, so the many tiny
// changes at deep levels are not lost (double state + float forces is the
// WebAssembly build).
// The energy budget's reference scale M^2 / R (see Params::energyAcc): M the total
// mass, R the mass-weighted mean distance from the center of mass (at least the
// softening). Computed from a state (the initial one), not per step.
template <typename Real>
Real energyScale(const Bodies<Real>& b, const Params<Real>& p) {
    Real M = 0, cx = 0, cy = 0, cz = 0;
    for (uint i = 0; i < b.n; i++) { M += b.m[i]; cx += b.m[i] * b.x[i]; cy += b.m[i] * b.y[i]; cz += b.m[i] * b.z[i]; }
    if (!(M > 0)) return 0;
    cx /= M; cy /= M; cz /= M;
    Real R = 0;
    for (uint i = 0; i < b.n; i++) {
        const Real dx = b.x[i] - cx, dy = b.y[i] - cy, dz = b.z[i] - cz;
        R += b.m[i] * sqrt_(dx * dx + dy * dy + dz * dz);
    }
    R /= M;
    const Real soft = sqrt_(p.eps2);
    if (R < soft) R = soft;
    return R > 0 ? M * M / R : 0;
}

template <typename State, typename Force = State>
class Integrator {
public:
    Integrator(Bodies<State>& bodies, const Params<State>& params, Arena& arena) : b(bodies), p(params), a(arena) {
        pf.G = Force(p.G); pf.eps2 = Force(p.eps2); pf.eta = Force(p.eta); pf.theta = Force(p.theta); pf.bodySoft = Force(p.bodySoft);
        pf.maxDepth = p.maxDepth; pf.leafSize = p.leafSize; pf.treeMin = p.treeMin; pf.groupSize = p.groupSize;
        if (p.energyAcc > 0 && !(p.energyScale > 0)) p.energyScale = energyScale(b, p);
        p.budget = p.energyAcc > 0 ? p.energyAcc * p.energyScale : 0;
        pf.energyAcc = Force(p.energyAcc); pf.energyScale = Force(p.energyScale); pf.budget = Force(p.budget);
    }

    State budgetScale() const { return p.energyScale; }

    Stats stats;

    // Advance all bodies by `count` steps of dt.
    void step(State dt, uint count = 1) {
        const unsigned long mark = a.mark();
        uint* all = a.alloc<uint>(b.n);
        for (uint i = 0; i < b.n; i++) all[i] = i;
        evolve(all, b.n, dt, count, 0);
        a.release(mark);
    }

    // Fixed-step kick-drift-kick leapfrog over all bodies (the pages' old
    // integrator), with the same force computation; tree or direct sums.
    void fixedSteps(State dt, uint count, bool tree) {
        const unsigned long mark = a.mark();
        const uint n = b.n;
        uint* all = a.alloc<uint>(n);
        State *ax = a.alloc<State>(n), *ay = a.alloc<State>(n), *az = a.alloc<State>(n), *tau = a.alloc<State>(n);
        for (uint i = 0; i < n; i++) all[i] = i;
        const uint treeMin = pf.treeMin;
        pf.treeMin = tree ? 0 : 0xffffffffu;
        compute(all, n, ax, ay, az, tau, 0);
        for (uint s = 0; s < count; s++) {
            kickAll(all, n, ax, ay, az, dt / 2);
            for (uint i = 0; i < n; i++) { b.x[i] += b.vx[i] * dt; b.y[i] += b.vy[i] * dt; b.z[i] += b.vz[i] * dt; }
            compute(all, n, ax, ay, az, tau, 0);
            kickAll(all, n, ax, ay, az, dt / 2);
        }
        pf.treeMin = treeMin;
        a.release(mark);
    }

private:
    Bodies<State>& b;
    Params<State> p; // a copy: the constructor sets the energy budget
    Params<Force> pf;
    Arena& a;

    void kickAll(const uint* set, uint n, const State* ax, const State* ay, const State* az, State dt) {
        for (uint k = 0; k < n; k++) {
            const uint i = set[k];
            b.vx[i] += ax[k] * dt; b.vy[i] += ay[k] * dt; b.vz[i] += az[k] * dt;
        }
    }

    // Accelerations of the members of `set` from the other members, and each
    // member's shortest pair step, in set order. Steps are only needed below
    // tauNeed (the level's dt; 0: not at all); larger ones may be approximate.
    // The set is gathered relative to its first member. Trees (large sets) run
    // in Force precision; direct sums (small sets: the deep levels, where tight
    // pairs are) in State precision, since a fast body's kick subtracts its fast
    // set's force from the full one: in float, two huge, nearly equal numbers.
    // Results are in State precision (the per-level arrays are small).
    void compute(const uint* set, uint n, State* ax, State* ay, State* az, State* tau, State tauNeed) {
        const unsigned long mark = a.mark();
        if (n >= pf.treeMin) {
            Bodies<Force> f = gather<Force>(set, n);
            uint* ident = a.alloc<uint>(n);
            for (uint k = 0; k < n; k++) ident[k] = k;
            if constexpr (sizeof(Force) == sizeof(State)) {
                stats.interactions += Tree<Force>::compute(f, pf, ident, n, pf.theta, pf.leafSize, a, ax, ay, az, tau, Force(tauNeed));
            } else {
                Force *fx = a.alloc<Force>(n), *fy = a.alloc<Force>(n), *fz = a.alloc<Force>(n), *ft = a.alloc<Force>(n);
                stats.interactions += Tree<Force>::compute(f, pf, ident, n, pf.theta, pf.leafSize, a, fx, fy, fz, ft, Force(tauNeed));
                for (uint k = 0; k < n; k++) { ax[k] = State(fx[k]); ay[k] = State(fy[k]); az[k] = State(fz[k]); tau[k] = State(ft[k]); }
            }
        } else {
            Bodies<State> f = gather<State>(set, n);
            direct(f, p, ax, ay, az, tau, tauNeed);
            stats.interactions += double(n) * (n - 1);
        }
        a.release(mark);
    }

    // For the fast members of `set` (isFast, in set order): the acceleration from
    // the slow members only, in set order (other entries untouched). Computed
    // directly rather than as (set force) - (fast-set force): for a tight fast
    // pair those are two huge, nearly equal numbers, and any difference in how
    // they were computed (tree approximation, float positions) would remain as a
    // spurious force. Trees: the set's tree with the fast members' masses zeroed,
    // walked only by the groups (the same as in compute()) that hold fast members.
    // (Measured: as good as the subtraction on galaxies, 30x better on a dense
    // cluster with trees; a variant keeping the full tree and subtracting each far
    // node's fast monopole was no better.)
    void slowOn(const uint* set, uint n, const unsigned char* isFast, State* sx, State* sy, State* sz) {
        const unsigned long mark = a.mark();
        if (n >= pf.treeMin) {
            Bodies<Force> f = gather<Force>(set, n);
            for (uint k = 0; k < n; k++) if (isFast[k]) f.m[k] = 0;
            uint* ident = a.alloc<uint>(n);
            for (uint k = 0; k < n; k++) ident[k] = k;
            Force *fx = a.alloc<Force>(n), *fy = a.alloc<Force>(n), *fz = a.alloc<Force>(n), *ft = a.alloc<Force>(n);
            stats.interactions += Tree<Force>::compute(f, pf, ident, n, pf.theta, pf.leafSize, a, fx, fy, fz, ft, Force(0), isFast);
            for (uint k = 0; k < n; k++) if (isFast[k]) { sx[k] = State(fx[k]); sy[k] = State(fy[k]); sz[k] = State(fz[k]); }
        } else {
            Bodies<State> f = gather<State>(set, n);
            uint* slow = a.alloc<uint>(n);
            uint ns = 0;
            for (uint k = 0; k < n; k++) if (!isFast[k]) slow[ns++] = k;
            for (uint k = 0; k < n; k++) {
                if (!isFast[k]) continue;
                State ax = 0, ay = 0, az = 0;
                const State px = f.x[k], py = f.y[k], pz = f.z[k];
                const State rk = f.r ? f.r[k] : 0;
                for (uint q = 0; q < ns; q++) {
                    const uint l = slow[q];
                    const State dx = f.x[l] - px, dy = f.y[l] - py, dz = f.z[l] - pz;
                    const State r2 = dx * dx + dy * dy + dz * dz + (f.r ? pairEps2(p, rk, f.r[l]) : p.eps2);
                    const State s = p.G * f.m[l] / (r2 * sqrt_(r2));
                    ax += dx * s; ay += dy * s; az += dz * s;
                }
                sx[k] = ax; sy[k] = ay; sz[k] = az;
                stats.interactions += ns;
            }
        }
        a.release(mark);
    }


    template <typename T>
    Bodies<T> gather(const uint* set, uint n) {
        Bodies<T> f{n, a.alloc<T>(n), a.alloc<T>(n), a.alloc<T>(n), a.alloc<T>(n), a.alloc<T>(n), a.alloc<T>(n), a.alloc<T>(n)};
        if (b.r && p.bodySoft > 0) f.r = a.alloc<T>(n);
        const uint r = set[0];
        const State ox = b.x[r], oy = b.y[r], oz = b.z[r], ovx = b.vx[r], ovy = b.vy[r], ovz = b.vz[r];
        for (uint k = 0; k < n; k++) {
            const uint i = set[k];
            f.x[k] = T(b.x[i] - ox); f.y[k] = T(b.y[i] - oy); f.z[k] = T(b.z[i] - oz);
            f.vx[k] = T(b.vx[i] - ovx); f.vy[k] = T(b.vy[i] - ovy); f.vz[k] = T(b.vz[i] - ovz);
            f.m[k] = T(b.m[i]);
            if (f.r) f.r[k] = T(b.r[i]);
        }
        return f;
    }

    // Direct sums, targets in the inner loop (contiguous, no reductions: they
    // vectorize). Every pair is evaluated from both sides, so momentum is exact
    // up to rounding.
    template <typename T>
    static void direct(const Bodies<T>& f, const Params<T>& q, T* ax, T* ay, T* az, T* tau, T tauNeed) {
        if (f.r) directSized(f, q, ax, ay, az, tau, tauNeed);
        else directPlain(f, q, ax, ay, az, tau, tauNeed);
    }

    // With radii (pairs of bodies with a size: their own softening) or without (the
    // loops unchanged).
    template <typename T>
    static void directSized(const Bodies<T>& f, const Params<T>& q, T* ax, T* ay, T* az, T* tau, T tauNeed) {
        const uint n = f.n;
        for (uint k = 0; k < n; k++) { ax[k] = ay[k] = az[k] = 0; tau[k] = T(1e30); }
        for (uint l = 0; l < n; l++) {
            const T sx = f.x[l], sy = f.y[l], sz = f.z[l], sm = f.m[l], gm = q.G * f.m[l], sr = f.r[l];
            const T svx = f.vx[l], svy = f.vy[l], svz = f.vz[l];
            for (uint k = 0; k < n; k++) {
                const T dx = sx - f.x[k], dy = sy - f.y[k], dz = sz - f.z[k];
                const T r2 = dx * dx + dy * dy + dz * dz + pairEps2(q, sr, f.r[k]);
                const T inv3 = r2 > 0 ? 1 / (r2 * sqrt_(r2)) : 0;
                const T s = gm * inv3;
                ax[k] += dx * s; ay[k] += dy * s; az[k] += dz * s;
            }
            if (tauNeed > 0) {
                for (uint k = 0; k < n; k++) {
                    const T t = pairStepBranchless(q, sx - f.x[k], sy - f.y[k], sz - f.z[k], svx - f.vx[k], svy - f.vy[k], svz - f.vz[k], f.m[k] + sm, f.m[k] * sm, pairEps2(q, sr, f.r[k]));
                    tau[k] = (k != l && t < tau[k]) ? t : tau[k];
                }
            }
        }
    }

    template <typename T>
    static void directPlain(const Bodies<T>& f, const Params<T>& q, T* ax, T* ay, T* az, T* tau, T tauNeed) {
        const uint n = f.n;
        for (uint k = 0; k < n; k++) { ax[k] = ay[k] = az[k] = 0; tau[k] = T(1e30); }
        for (uint l = 0; l < n; l++) {
            const T sx = f.x[l], sy = f.y[l], sz = f.z[l], sm = f.m[l], gm = q.G * f.m[l];
            const T svx = f.vx[l], svy = f.vy[l], svz = f.vz[l];
            for (uint k = 0; k < n; k++) {
                const T dx = sx - f.x[k], dy = sy - f.y[k], dz = sz - f.z[k];
                const T r2 = dx * dx + dy * dy + dz * dz + q.eps2;
                const T inv3 = r2 > 0 ? 1 / (r2 * sqrt_(r2)) : 0; // self (eps = 0): no force
                const T s = gm * inv3;
                ax[k] += dx * s; ay[k] += dy * s; az[k] += dz * s;
            }
            if (tauNeed > 0) {
                for (uint k = 0; k < n; k++) {
                    const T t = pairStepBranchless(q, sx - f.x[k], sy - f.y[k], sz - f.z[k], svx - f.vx[k], svy - f.vy[k], svz - f.vz[k], f.m[k] + sm, f.m[k] * sm, q.eps2);
                    tau[k] = (k != l && t < tau[k]) ? t : tau[k];
                }
            }
        }
    }

    // Kick: slow members with the whole set's pull, fast members with the slow
    // members' pull only (their mutual forces belong to the level below).
    void kick(const uint* set, uint n, const unsigned char* isFast, const State* ax, const State* ay, const State* az,
              const State* sx, const State* sy, const State* sz, State dt) {
        for (uint k = 0; k < n; k++) {
            const uint i = set[k];
            const bool f = isFast[k];
            b.vx[i] += (f ? sx[k] : ax[k]) * dt; b.vy[i] += (f ? sy[k] : ay[k]) * dt; b.vz[i] += (f ? sz[k] : az[k]) * dt;
        }
    }

    void evolve(const uint* set, uint n, State dt, uint steps, uint depth) {
        if (n == 0) return;
        if (depth > stats.deepest) stats.deepest = depth;
        if (depth < 48) {
            stats.levelSteps[depth] += steps;
            stats.levelBodies[depth] += double(n) * steps;
            if (n > stats.levelMax[depth]) stats.levelMax[depth] = n;
        }
        if (n == 1) { // a lone body just drifts
            const uint i = set[0];
            b.x[i] += b.vx[i] * dt * steps; b.y[i] += b.vy[i] * dt * steps; b.z[i] += b.vz[i] * dt * steps;
            return;
        }
        const unsigned long mark = a.mark();
        State *ax = a.alloc<State>(n), *ay = a.alloc<State>(n), *az = a.alloc<State>(n), *tau = a.alloc<State>(n);
        uint* fast = a.alloc<uint>(n);
        unsigned char* isFast = a.alloc<unsigned char>(n);
        State *sx = a.alloc<State>(n), *sy = a.alloc<State>(n), *sz = a.alloc<State>(n);

        compute(set, n, ax, ay, az, tau, dt);
        for (uint s = 0; s < steps; s++) {
            // Split by the steps at the start of this step.
            uint nf = 0;
            const bool canSplit = depth < p.maxDepth;
            for (uint k = 0; k < n; k++) {
                isFast[k] = canSplit && tau[k] < dt;
                if (isFast[k]) fast[nf++] = set[k];
            }
            stats.fastBodies += nf;
            if (nf > 0) slowOn(set, n, isFast, sx, sy, sz);
            kick(set, n, isFast, ax, ay, az, sx, sy, sz, dt / 2);
            for (uint k = 0; k < n; k++) {
                if (isFast[k]) continue;
                const uint i = set[k];
                b.x[i] += b.vx[i] * dt; b.y[i] += b.vy[i] * dt; b.z[i] += b.vz[i] * dt;
            }
            if (nf > 0) evolve(fast, nf, dt / 2, 2, depth + 1);
            compute(set, n, ax, ay, az, tau, dt); // reused by the next step (slow members)
            if (nf > 0) slowOn(set, n, isFast, sx, sy, sz);
            kick(set, n, isFast, ax, ay, az, sx, sy, sz, dt / 2);
        }
        a.release(mark);
    }
};

// Fixed-step kick-drift-kick leapfrog over all bodies (what the pages did),
// direct sums or tree, with force reuse; for comparison.
template <typename Real>
void leapfrog(Bodies<Real>& b, const Params<Real>& p, Real dt, uint steps, Arena& a, Stats& stats, bool tree = false) {
    Integrator<Real> integ(b, p, a);
    integ.fixedSteps(dt, steps, tree);
    stats.interactions += integ.stats.interactions;
}

} // namespace hhs
