// Shared types of the hierarchical integrator (see hhs.hpp): bodies, parameters,
// statistics and the pair time step criterion. Freestanding C++.
#pragma once

namespace hhs {

typedef unsigned int uint;

template <typename Real>
struct Bodies {
    uint n;
    Real *x, *y, *z, *vx, *vy, *vz, *m;
    // Physical radii of planets, stars and black holes, 0 for particles and debris (null:
    // none anywhere). A pair of two bodies with radii is softened by the larger radius
    // times Params::bodySoft, never less than eps2 (pairEps2).
    Real* r = nullptr;
};

template <typename Real>
struct Params {
    Real G = 1;
    Real eps2 = 0;      // Plummer softening squared
    Real bodySoft = 0;  // pairs of bodies with radii (Bodies::r): softened by bodySoft x the larger radius (0: off)
    Real eta = 0.01;    // time step accuracy (0.01: error flat over 10^4 eccentric orbits; 0.03, HUAYNO's default, slowly drifts)
    uint maxDepth = 40; // deepest level (dt / 2^maxDepth); deeper pairs stay at this level
    Real theta = 0.5;   // tree opening angle
    uint leafSize = 8;  // tree leaf bucket
    uint treeMin = 1024; // sets of at least this many bodies use a tree, smaller ones direct sums
    uint groupSize = 32; // tree walk: bodies sharing one walk (1: the per-body reference walk)
    // Energy budget (0: off). A pass with steps eta x (the pair's time scale) gets the
    // pair's energy wrong by about eta^2 x its interaction energy G mi mj / r: tiny for a
    // light particle, a large share of everything for two suns. So a pair's eta is also
    // capped by sqrt(budget / (G mi mj / r)), budget = energyAcc x G M^2 / R: a fixed
    // reference energy of the system (M: total mass, R: mass-weighted mean distance from
    // the center of mass), taken from the initial state (energyScale = M^2 / R; 0: the
    // integrator computes it when constructed) and not per step: then a pair's eta is a
    // fixed function of its own separation, and the scheme stays time-symmetric (per
    // step, two suns alone would set R = r/2 themselves). G cancels, so it is left out of
    // both. Continuous in the masses: no list of heavy bodies.
    Real energyAcc = 1e-6; // 0: off
    Real energyScale = 0;  // M^2 / R of the initial state (0: computed by the integrator)
    Real budget = 0;       // energyAcc x energyScale (set by the integrator)
};

struct Stats {
    double interactions = 0; // body-source force (and step) evaluations
    uint deepest = 0;        // deepest level reached
    double fastBodies = 0;   // sum over level steps of fast-set sizes
    // per depth: level steps taken, the sum and the largest of their set sizes
    double levelSteps[48] = {}, levelBodies[48] = {};
    uint levelMax[48] = {};
};

// Optional parallel-for, set by a threaded build (the WebAssembly one): run
// fn(ctx, job, thread) for every job in [0, jobs), thread < threads, and
// return when all are done. Unset: everything runs on the calling thread.
struct Parallel {
    uint threads = 1;
    void (*run)(uint jobs, void (*fn)(void*, uint job, uint thread), void* ctx) = nullptr;
};
inline Parallel parallel;

// "Infinite" times are 1e30: finite in float too (inf * 0 would be NaN).
static inline double sqrt_(double v) { return __builtin_sqrt(v); }
static inline float sqrt_(float v) { return __builtin_sqrtf(v); } // not through double

// The softening² of a pair with radii ri and rj (Bodies::r; 0: not a body with a size):
// eps2, or (bodySoft x the larger radius)² if both have a size and that is larger.
// Branch-free (vectorizes).
template <typename Real>
static inline Real pairEps2(const Params<Real>& p, Real ri, Real rj) {
    const Real e = p.bodySoft * (ri > rj ? ri : rj);
    const Real e2 = e * e;
    return (ri > 0 && rj > 0 && e2 > p.eps2) ? e2 : p.eps2;
}

// Time step of a pair with separation d, relative velocity dv and total mass
// msum: the shorter of the free-fall time sqrt(r^3 / G msum) / sqrt(2) and the
// fly-by time r / |dv| (relaxed for weak fly-bys, see below), time-symmetrized
// as in HUAYNO: divided by (1 - dtau/2), where dtau is that time scale's rate of
// change along the relative motion (shorter while approaching, longer while
// receding). dtau is clamped to [-1, 1]: the symmetrization is a first-order
// correction (a factor between 2/3 and 2). Unclamped, the fly-by time's rate
// of change contains G msum / (r dv^2), which blows up for pairs moving almost
// together and collapsed their (irrelevant, huge) fly-by time to almost nothing.
//
// With an energy budget, eta is the pair's own: min(eta, sqrt(budget r / (mi mj)))
// (mprod = mi mj); where the budget is the limit, it grows like sqrt(r), which
// adds r'/(2r) to the time scale's rate of change. eps2: the pair's softening² (pairEps2).
template <typename Real>
static Real pairStepRaw(const Params<Real>& p, Real dx, Real dy, Real dz, Real dvx, Real dvy, Real dvz, Real msum, Real mprod, Real eps2) {
    const Real r2 = dx * dx + dy * dy + dz * dz + eps2;
    const Real r = sqrt_(r2);
    const Real mu = p.G * msum;
    const Real vdotr2 = (dvx * dx + dvy * dy + dvz * dz) / r2;
    const Real dv2 = dvx * dvx + dvy * dvy + dvz * dvz;
    Real eta = p.eta, detaRate = 0; // the pair's eta and d(ln eta)/dt
    if (p.budget > 0 && mprod > 0) {
        const Real cap = sqrt_(p.budget * r / mprod);
        if (cap < eta) { eta = cap; detaRate = vdotr2 / 2; }
    }
    Real tau = Real(1e30), dtau = 0;
    if (mu > 0) {
        tau = eta * sqrt_(r2 * r / mu) / sqrt_(Real(2));
        dtau = (Real(1.5) * vdotr2 + detaRate) * tau;
    }
    if (dv2 > 0) {
        Real fb = eta * r / sqrt_(dv2);
        // Weak fly-bys don't need resolving: a pass deflects the relative velocity
        // by about 1/x, x = r dv^2 / G msum. Beyond x = 1/eta even an unresolved
        // pass changes the orbit by less than eta, so the step is relaxed by
        // sqrt(x eta) (light softened particles passing each other in a galaxy;
        // strong encounters, x <~ 1, are unaffected).
        const Real x = mu > 0 ? r * dv2 / mu : Real(1e30);
        if (x * eta > 1) fb *= sqrt_(x * eta);
        if (fb < tau) {
            tau = fb;
            dtau = fb * (vdotr2 * (1 + (mu > 0 ? mu / (dv2 * r) : Real(0))) + detaRate);
        }
    }
    if (dtau > 1) dtau = 1;
    if (dtau < -1) dtau = -1;
    return tau / (1 - dtau / 2);
}

// The same as pairStepRaw, written with selects instead of branches so that
// loops over it vectorize. Callers mask out zero-distance pairs (self).
template <typename Real>
static inline Real pairStepBranchless(const Params<Real>& p, Real dx, Real dy, Real dz, Real dvx, Real dvy, Real dvz, Real msum, Real mprod, Real eps2) {
    const Real big = Real(1e30);
    const Real r2 = dx * dx + dy * dy + dz * dz + eps2;
    const Real r = sqrt_(r2);
    const Real mu = p.G * msum;
    const bool massive = mu > 0;
    const Real muSafe = massive ? mu : 1;
    const Real vdotr2 = (dvx * dx + dvy * dy + dvz * dz) / r2;
    const Real dv2 = dvx * dvx + dvy * dvy + dvz * dvz;
    const bool moving = dv2 > 0;
    const Real dv2Safe = moving ? dv2 : 1;
    // the pair's eta (energy budget)
    const Real capArg = p.budget * r / (mprod > 0 ? mprod : Real(1));
    const bool capped = p.budget > 0 && mprod > 0 && capArg < p.eta * p.eta;
    const Real eta = capped ? sqrt_(capArg) : p.eta;
    const Real detaRate = capped ? vdotr2 / 2 : 0;
    // free fall
    const Real tff = massive ? eta * sqrt_(r2 * r / muSafe) * Real(0.7071067811865476) : big;
    const Real dff = massive ? (Real(1.5) * vdotr2 + detaRate) * tff : 0;
    // fly-by, relaxed for weak fly-bys
    Real fb = eta * r / sqrt_(dv2Safe);
    const Real xe = (massive ? r * dv2 / muSafe : big) * eta;
    fb = xe > 1 ? fb * sqrt_(xe) : fb;
    const Real dfb = fb * (vdotr2 * (1 + (massive ? mu / (dv2Safe * r) : 0)) + detaRate);
    // only the shorter time is symmetrized
    const bool useFb = moving && fb < tff;
    const Real tau = useFb ? fb : tff;
    Real dtau = useFb ? dfb : (massive ? dff : 0);
    dtau = dtau > 1 ? 1 : dtau;
    dtau = dtau < -1 ? -1 : dtau;
    return tau / (1 - dtau / 2);
}

template <typename Real>
static inline Real pairStep(const Bodies<Real>& b, const Params<Real>& p, uint i, uint j) {
    return pairStepRaw(p, b.x[j] - b.x[i], b.y[j] - b.y[i], b.z[j] - b.z[i],
                       b.vx[j] - b.vx[i], b.vy[j] - b.vy[i], b.vz[j] - b.vz[i], b.m[i] + b.m[j], b.m[i] * b.m[j],
                       b.r ? pairEps2(p, b.r[i], b.r[j]) : p.eps2);
}

} // namespace hhs
