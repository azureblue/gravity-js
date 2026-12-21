// Tests of the hierarchical-splitting integrator (src/integrator/hhs.hpp) against
// the fixed-step leapfrog the pages use today. Double precision throughout.
//   make -C tests && ./tests/hhs_tests
#include "../src/integrator/hhs.hpp"
#include <cmath>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <random>
#include <vector>

using hhs::Bodies;
using hhs::Params;
using hhs::Stats;
typedef unsigned int uint;

struct Sim {
    std::vector<double> x, y, z, vx, vy, vz, m;
    Params<double> p;
    Bodies<double> view() { return {uint(m.size()), x.data(), y.data(), z.data(), vx.data(), vy.data(), vz.data(), m.data()}; }
    void add(double px, double py, double pvx, double pvy, double pm) {
        x.push_back(px); y.push_back(py); z.push_back(0); vx.push_back(pvx); vy.push_back(pvy); vz.push_back(0); m.push_back(pm);
    }
    size_t n() const { return m.size(); }
    double energy() const {
        double e = 0;
        for (size_t i = 0; i < n(); i++) {
            e += 0.5 * m[i] * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
            for (size_t j = i + 1; j < n(); j++) {
                const double dx = x[j] - x[i], dy = y[j] - y[i], dz = z[j] - z[i];
                e -= p.G * m[i] * m[j] / std::sqrt(dx * dx + dy * dy + dz * dz + p.eps2);
            }
        }
        return e;
    }
    double momentum() const {
        double px = 0, py = 0, pz = 0;
        for (size_t i = 0; i < n(); i++) { px += m[i] * vx[i]; py += m[i] * vy[i]; pz += m[i] * vz[i]; }
        return std::sqrt(px * px + py * py + pz * pz);
    }
    double angularMomentum() const {
        double l = 0;
        for (size_t i = 0; i < n(); i++) l += m[i] * (x[i] * vy[i] - y[i] * vx[i]);
        return l;
    }
    void zeroMomentum() {
        double px = 0, py = 0, mt = 0, cx = 0, cy = 0;
        for (size_t i = 0; i < n(); i++) { px += m[i] * vx[i]; py += m[i] * vy[i]; mt += m[i]; cx += m[i] * x[i]; cy += m[i] * y[i]; }
        for (size_t i = 0; i < n(); i++) { vx[i] -= px / mt; vy[i] -= py / mt; x[i] -= cx / mt; y[i] -= cy / mt; }
    }
    double dist(size_t i, size_t j) const { return std::hypot(x[i] - x[j], y[i] - y[j]); }
};

// Memory for the integrators.
static std::vector<char> arenaMemory(size_t(1) << 30);

// Runs `sim` for time T with base step dt, either with HHS or with the fixed
// leapfrog (tree or direct forces). `each` is called after every base step.
template <typename F>
Stats run(Sim& sim, double T, double dt, bool useHhs, F each, bool treeLeapfrog = false) {
    auto b = sim.view();
    Stats st;
    hhs::Arena arena{arenaMemory.data(), arenaMemory.size()};
    // FLOAT_FORCES=1: double positions/velocities with float forces and pair steps
    // (what the WebAssembly build does).
    static const bool floatForces = std::getenv("FLOAT_FORCES") != nullptr;
    hhs::Integrator<double> integ(b, sim.p, arena);
    hhs::Integrator<double, float> integF(b, sim.p, arena);
    const long steps = std::lround(T / dt);
    for (long s = 0; s < steps; s++) {
        if (useHhs) { if (floatForces) integF.step(dt); else integ.step(dt); }
        else if (floatForces) integF.fixedSteps(dt, 1, treeLeapfrog);
        else hhs::leapfrog(b, sim.p, dt, 1, arena, st, treeLeapfrog);
        each();
    }
    if (useHhs) st = floatForces ? integF.stats : integ.stats;
    else if (floatForces) st = integF.stats;
    return st;
}
Stats run(Sim& sim, double T, double dt, bool useHhs) { return run(sim, T, dt, useHhs, [] {}); }

// Position/velocity on a Kepler orbit around mass mu, from (a, e, L, peri) in degrees (as in presets.js).
void kepler(double a, double e, double L, double peri, double mu, double& x, double& y, double& vx, double& vy) {
    const double rad = M_PI / 180, M = (L - peri) * rad;
    double E = M;
    for (int i = 0; i < 50; i++) E -= (E - e * std::sin(E) - M) / (1 - e * std::cos(E));
    const double nu = 2 * std::atan2(std::sqrt(1 + e) * std::sin(E / 2), std::sqrt(1 - e) * std::cos(E / 2));
    const double r = a * (1 - e * std::cos(E)), p = a * (1 - e * e), w = peri * rad;
    const double vr = std::sqrt(mu / p) * e * std::sin(nu), vt = std::sqrt(mu / p) * (1 + e * std::cos(nu));
    const double th = nu + w, c = std::cos(th), s = std::sin(th);
    x = r * c; y = r * s; vx = vr * c - vt * s; vy = vr * s + vt * c;
}

const char* verdict(double relE) { return std::fabs(relE) < 1e-4 ? "good" : std::fabs(relE) < 1e-2 ? "fair" : "BAD"; }

void header(const char* title) { std::printf("\n== %s\n", title); }
void line(const char* label, double relE, const Stats& st, const char* extra = "") {
    std::printf("  %-34s |dE/E| %9.2e  %-4s  interactions %9.3g  deepest %2u  %s\n", label, std::fabs(relE), verdict(relE), st.interactions, st.deepest, extra);
}

int main(int argc, char** argv) {
    char buf[256];
    // ./hhs_tests [test numbers...]: run only those
    auto want = [&](int t) {
        if (argc < 2) return true;
        for (int i = 1; i < argc; i++) if (std::atoi(argv[i]) == t) return true;
        return false;
    };

    if (want(1)) {
    // 1. Two suns falling head-on from rest (softened, so they pass through each other).
    header("1. Two suns, head-on from rest 1 apart, eps = 0.001, t = 3");
    for (int mode = 0; mode < 3; mode++) {
        Sim s; s.p.eps2 = 1e-6;
        s.add(-0.5, 0, 0, 0, 1); s.add(0.5, 0, 0, 0, 1);
        const double E0 = s.energy();
        double maxSep = 0, t = 0;
        const double dt = mode == 1 ? 1e-5 : 0.001;
        Stats st = run(s, 3, dt, mode == 2, [&] { t += dt; if (t > 0.6) maxSep = std::max(maxSep, s.dist(0, 1)); });
        std::snprintf(buf, sizeof buf, "max separation after the pass %.3f (exact: <= 1)", maxSep);
        line(mode == 0 ? "fixed leapfrog dt = 0.001" : mode == 1 ? "fixed leapfrog dt = 1e-5" : "HHS dt = 0.001", (s.energy() - E0) / E0, st, buf);
    }

    }
    if (want(2)) {
    // 2. Two suns on an eccentric orbit: one pass at closest distance q (eps = 1e-5).
    header("2. Two suns, one close pass at distance q (eps = 1e-5), page step 0.002");
    for (double q : {0.01, 0.001, 0.0001}) for (int useHhs = 0; useHhs < 2; useHhs++) {
        Sim s; s.p.eps2 = 1e-10;
        const double a = (1 + q) / 2, v = std::sqrt(2 * (2 / 1.0 - 1 / a)); // relative speed at the far point (mu = 2)
        s.add(-0.5, 0, 0, -v / 2, 1); s.add(0.5, 0, 0, v / 2, 1);
        const double E0 = s.energy(), period = 2 * M_PI * std::sqrt(a * a * a / 2);
        Stats st = run(s, 1.05 * period, 0.002, useHhs);
        std::snprintf(buf, sizeof buf, "q = %-7g %s", q, useHhs ? "HHS" : "fixed leapfrog");
        line(buf, (s.energy() - E0) / E0, st);
    }

    }
    if (want(3)) {
    // 3. A planet on an e = 0.9 orbit for 1000 orbits.
    header("3. Planet (1e-3) on an e = 0.9 orbit around a sun, 1000 orbits");
    for (int mode = 0; mode < 3; mode++) {
        Sim s;
        double x, y, vx, vy;
        kepler(1, 0.9, 180, 0, 1.001, x, y, vx, vy); // start at the far point
        s.add(0, 0, 0, 0, 1); s.add(x, y, vx, vy, 1e-3); s.zeroMomentum();
        const double E0 = s.energy(), L0 = s.angularMomentum(), T = 1000 * 2 * M_PI / std::sqrt(1.001);
        const double dt = mode == 0 ? 0.002 : mode == 1 ? 0.0002 : 0.05;
        Stats st = run(s, T, dt, mode == 2);
        std::snprintf(buf, sizeof buf, "angular momentum error %.1e", std::fabs(s.angularMomentum() / L0 - 1));
        line(mode == 0 ? "fixed leapfrog dt = 0.002" : mode == 1 ? "fixed leapfrog dt = 0.0002" : "HHS dt = 0.05 (25x larger)", (s.energy() - E0) / E0, st, buf);
    }

    }
    if (want(4)) {
    // 4. Solar system (Sun, planets, Pluto, Moon) for 100 years vs a tiny-step reference.
    header("4. Solar system, 100 years (vs fixed leapfrog dt = 2e-5 as reference)");
    struct Pl { double a, e, L, peri, m; };
    const Pl planets[] = {{0.38710, 0.20563, 252.25, 77.46, 1.6601e-7}, {0.72333, 0.00677, 181.98, 131.60, 2.4478e-6},
                          {1.00000, 0.01671, 100.46, 102.94, 3.0035e-6}, {1.52368, 0.09340, 355.45, 336.04, 3.2272e-7},
                          {5.20260, 0.04849, 34.40, 14.33, 9.5479e-4}, {9.55491, 0.05551, 49.94, 93.06, 2.8589e-4},
                          {19.2184, 0.04630, 313.23, 173.01, 4.3662e-5}, {30.1104, 0.00899, 304.88, 48.12, 5.1514e-5},
                          {39.482, 0.2488, 238.93, 224.07, 6.58e-9}};
    auto solar = [&] {
        Sim s; s.p.eps2 = 1e-10;
        s.add(0, 0, 0, 0, 1);
        for (const Pl& pl : planets) { double x, y, vx, vy; kepler(pl.a, pl.e, pl.L, pl.peri, 1 + pl.m, x, y, vx, vy); s.add(x, y, vx, vy, pl.m); }
        double x, y, vx, vy; kepler(0.0025696, 0.0549, 218.32, 83.35, 3.0035e-6 + 3.6943e-8, x, y, vx, vy);
        s.add(s.x[3] + x, s.y[3] + y, s.vx[3] + vx, s.vy[3] + vy, 3.6943e-8);
        s.zeroMomentum();
        return s;
    };
    const double years100 = 100 * 2 * M_PI;
    Sim ref = solar();
    run(ref, years100, 2e-5, false);
    for (int mode = 0; mode < 4; mode++) {
        Sim s = solar();
        const double E0 = s.energy();
        double moonMin = 1, moonMax = 0;
        const double dt = mode == 0 ? 0.002 : mode == 1 ? 0.02 : mode == 2 ? 0.002 : 0.05;
        Stats st = run(s, years100, dt, mode >= 2, [&] { const double d = s.dist(3, 10); moonMin = std::min(moonMin, d); moonMax = std::max(moonMax, d); });
        std::snprintf(buf, sizeof buf, "Earth off by %.1e AU, Jupiter %.1e AU, Moon %.5f..%.5f AU",
                      s.dist(3, 3) + std::hypot(s.x[3] - ref.x[3], s.y[3] - ref.y[3]), std::hypot(s.x[5] - ref.x[5], s.y[5] - ref.y[5]), moonMin, moonMax);
        const char* label = mode == 0 ? "fixed leapfrog dt = 0.002" : mode == 1 ? "fixed leapfrog dt = 0.02" : mode == 2 ? "HHS dt = 0.002" : "HHS dt = 0.05";
        line(label, (s.energy() - E0) / E0, st, buf);
    }

    }
    if (want(5)) {
    // 5. A speck of debris diving at a sun (closest distance q).
    header("5. Debris (1e-13) diving at a sun, closest distance q, page step 0.002");
    for (double q : {0.01, 0.001}) for (int useHhs = 0; useHhs < 2; useHhs++) {
        Sim s; s.p.eps2 = 1e-10;
        const double a = (1 + q) / 2, v = std::sqrt(1 * (2 / 1.0 - 1 / a));
        s.add(0, 0, 0, 0, 1); s.add(1, 0, 0, v, 1e-13);
        // energy of the debris orbit (the system energy hardly notices a 1e-13 mass)
        auto orbitE = [&] { const double dvx = s.vx[1] - s.vx[0], dvy = s.vy[1] - s.vy[0]; return 0.5 * (dvx * dvx + dvy * dvy) - 1 / std::sqrt(s.dist(0, 1) * s.dist(0, 1) + 1e-10); };
        const double E0 = orbitE(), period = 2 * M_PI * std::sqrt(a * a * a);
        Stats st = run(s, 1.05 * period, 0.002, useHhs);
        std::snprintf(buf, sizeof buf, "q = %-6g %s", q, useHhs ? "HHS" : "fixed leapfrog");
        line(buf, (orbitE() - E0) / E0, st);
    }

    }

    // A small cluster (Plummer sphere), shared by tests 6 and 7.
    auto plummer = [] {
        Sim s; s.p.eps2 = 1e-8;
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> U(0, 1);
        const int n = 400;
        for (int i = 0; i < n; i++) {
            const double r = 1 / std::sqrt(std::pow(U(rng) * 0.99, -2.0 / 3.0) - 1), th = 2 * M_PI * U(rng);
            double q, g; do { q = U(rng); g = 0.1 * U(rng); } while (g > q * q * std::pow(1 - q * q, 3.5));
            const double v = q * std::sqrt(2) * std::pow(1 + r * r, -0.25), tv = 2 * M_PI * U(rng);
            s.add(r * std::cos(th), r * std::sin(th), v * std::cos(tv), v * std::sin(tv), 1.0 / n);
        }
        s.zeroMomentum();
        return s;
    };
    if (want(6)) {
    // 6. A small cluster (Plummer sphere, N = 400, equal masses, almost no softening).
    header("6. Plummer cluster, N = 400, eps = 1e-4, t = 2 (close encounters and binaries)");
    for (int mode = 0; mode < 4; mode++) {
        Sim s = plummer();
        const double E0 = s.energy(), P0 = 0;
        const double dt = mode == 0 ? 0.01 : mode == 1 ? 0.001 : mode == 2 ? 0.0001 : 0.01;
        Stats st = run(s, 2, dt, mode == 3);
        std::snprintf(buf, sizeof buf, "momentum %.1e", s.momentum() - P0);
        const char* label = mode == 0 ? "fixed leapfrog dt = 0.01" : mode == 1 ? "fixed leapfrog dt = 0.001" : mode == 2 ? "fixed leapfrog dt = 0.0001" : "HHS dt = 0.01";
        line(label, (s.energy() - E0) / E0, st, buf);
    }

    }
    if (want(7)) {
    // 7. The same cluster with tree forces at every level that has >= 64 bodies.
    header("7. Plummer cluster, N = 400, HHS dt = 0.01: direct sums vs trees (theta 0.5)");
    for (int useTree = 0; useTree < 2; useTree++) {
        Sim s = plummer();
        s.p.treeMin = useTree ? 64 : 1u << 30;
        const double E0 = s.energy();
        Stats st = run(s, 2, 0.01, true);
        std::snprintf(buf, sizeof buf, "momentum %.1e", s.momentum());
        line(useTree ? "HHS with trees" : "HHS with direct sums", (s.energy() - E0) / E0, st, buf);
    }

    }
    if (want(8)) {
    // 8. A galaxy disk of 20000 light particles around a central mass, with two
    //    suns making a close pass (q = 0.01) through it. Trees everywhere.
    header("8. Galaxy disk (20000 particles, eps 0.02) + two suns passing at q = 0.01 three units away, t = 1");
    auto galaxy = [] {
        Sim s; s.p.eps2 = 0.02 * 0.02;
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> U(0, 1);
        std::normal_distribution<double> N(0, 1);
        s.add(0, 0, 0, 0, 1);
        const int n = 20000;
        for (int i = 1; i < n; i++) {
            double r; do { r = -std::log(U(rng) * U(rng)) / 3; } while (r > 1 || r < 0.04);
            const double th = 2 * M_PI * U(rng), menc = 1 + (1 - (1 + 3 * r) * std::exp(-3 * r)) / (1 - 4 * std::exp(-3.0));
            const double v = std::sqrt(menc * r * r / std::pow(r * r + 4e-4, 1.5));
            s.add(r * std::cos(th), r * std::sin(th), -std::sin(th) * v + 0.06 * v * N(rng), std::cos(th) * v + 0.06 * v * N(rng), 1.0 / (n - 1));
        }
        // two suns on a relative orbit with closest approach 0.01, 3 units outside the galaxy (the
        // galaxy's tide on the pair is ~0.1% of their mutual pull and changes their orbit energy by a
        // known amount: see below)
        const double q = 0.01, a = (0.3 + q) / 2, v = std::sqrt(2 * (2 / 0.3 - 1 / a));
        s.add(2.85, 0, 0, -v / 2, 1); s.add(3.15, 0, 0, v / 2, 1);
        return s;
    };
    for (int mode = 0; mode < 2; mode++) {
        Sim s = galaxy();
        s.p.eta = 0.05;
        // overrides for a reference run (e.g. ETA8=0.01 THETA8=0.2)
        if (const char* e = std::getenv("ETA8")) s.p.eta = std::atof(e);
        if (const char* t = std::getenv("THETA8")) s.p.theta = std::atof(t);
        if (std::getenv("ONLY_HHS8") && mode == 0) continue;
        const size_t A = s.n() - 2, B = s.n() - 1;
        // energy of the suns' relative orbit (their own two-body energy; the disk barely perturbs it)
        auto pairE = [&] { const double dvx = s.vx[A] - s.vx[B], dvy = s.vy[A] - s.vy[B]; return 0.25 * (dvx * dvx + dvy * dvy) - 1 / std::sqrt(s.dist(A, B) * s.dist(A, B) + s.p.eps2); };
        const double E0 = s.energy(), P0 = pairE();
        double minSep = 1;
        const auto t0 = std::chrono::steady_clock::now();
        Stats st = run(s, 1, 0.001, mode == 1, [&] { minSep = std::min(minSep, s.dist(A, B)); }, true);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // The galaxy's tide changes the suns' orbit energy physically, so the check is the difference
        // from a reference, not from 0: +5.3e-4 from this test with ETA8=0.01 THETA8=0.2 (32 min);
        // +5.5e-4 for the two suns alone, with tiny steps and exact sums, in the field of the frozen
        // galaxy (suns_ref). eta 0.05 resolves the pair's passes too coarsely for this (~40 steps per
        // pass): the same suns around a point mass give +1.5e-4 at eta 0.05, +4.7e-4 at 0.01, against
        // +4.8e-4 converged.
        std::snprintf(buf, sizeof buf, "suns' orbit energy %+.2e (reference +5.3e-4), closest %.3f, %.1f s, fast bodies/step %.0f",
                      pairE() / P0 - 1, minSep, secs, st.fastBodies / 1000);
        line(mode == 0 ? "fixed tree leapfrog dt = 0.001" : "HHS (trees), eta 0.05, dt = 0.001", (s.energy() - E0) / E0, st, buf);
    }
    }
    return 0;
}
