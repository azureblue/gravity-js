// Profile HHS on a galaxy disk (+ two suns): time, fast bodies and depth per 50 steps.
#include "../src/integrator/hhs.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
typedef unsigned int uint;
int main(int argc, char** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 20000;
    const double eta = argc > 2 ? atof(argv[2]) : 0.05;
    const bool suns = argc > 3 ? atoi(argv[3]) : 1;
    const uint treeMin = argc > 4 ? atoi(argv[4]) : 1024;
    std::vector<double> x, y, z, vx, vy, vz, m;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> U(0, 1);
    std::normal_distribution<double> N(0, 1);
    auto add = [&](double a, double b, double c, double d, double e) { x.push_back(a); y.push_back(b); z.push_back(0); vx.push_back(c); vy.push_back(d); vz.push_back(0); m.push_back(e); };
    add(0, 0, 0, 0, 1);
    for (int i = 1; i < n; i++) {
        double r; do { r = -std::log(U(rng) * U(rng)) / 3; } while (r > 1 || r < 0.04);
        const double th = 2 * M_PI * U(rng), menc = 1 + (1 - (1 + 3 * r) * std::exp(-3 * r)) / (1 - 4 * std::exp(-3.0));
        const double v = std::sqrt(menc * r * r / std::pow(r * r + 4e-4, 1.5));
        add(r * std::cos(th), r * std::sin(th), -std::sin(th) * v + 0.06 * v * N(rng), std::cos(th) * v + 0.06 * v * N(rng), 1.0 / (n - 1));
    }
    if (suns) { const double q = 0.01, a = (0.3 + q) / 2, v = std::sqrt(2 * (2 / 0.3 - 1 / a)); add(0.45, 0, 0, -v / 2, 1); add(0.75, 0, 0, v / 2, 1); }
    hhs::Params<double> p; p.eps2 = 4e-4; p.eta = eta; p.treeMin = treeMin;
    hhs::Bodies<double> b{uint(x.size()), x.data(), y.data(), z.data(), vx.data(), vy.data(), vz.data(), m.data()};
    static std::vector<char> mem(size_t(1) << 30);
    hhs::Arena ar{mem.data(), mem.size()};
    hhs::Integrator<double> in(b, p, ar);
    if (argc > 5) { // fixed-step tree leapfrog instead
        hhs::Stats st;
        for (int block = 0; block < 6; block++) {
            const auto t0 = std::chrono::steady_clock::now();
            const double before = st.interactions;
            hhs::leapfrog(b, p, 0.001, 50, ar, st, true);
            std::printf("fixed  %3d-%3d: %6.2f s  interactions %.3g\n", block * 50, block * 50 + 49,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), st.interactions - before);
        }
        return 0;
    }
    for (int block = 0; block < 6; block++) {
        const auto t0 = std::chrono::steady_clock::now();
        const hhs::Stats before = in.stats;
        in.step(0.001, 50);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("steps %3d-%3d: %6.2f s  interactions %.3g  fast bodies/step %.0f  deepest %u\n", block * 50, block * 50 + 49, secs,
                    in.stats.interactions - before.interactions, (in.stats.fastBodies - before.fastBodies) / 50, in.stats.deepest);
        std::fflush(stdout);
    }
    // Why are bodies fast now? Shortest pair step by partner: central mass, suns, other particles.
    const uint nb = b.n, core = 0, s1 = suns ? nb - 2 : nb, s2 = suns ? nb - 1 : nb;
    int byCore = 0, bySuns = 0, byPart = 0, ffPart = 0, fbPart = 0;
    double rSum = 0; int rCount = 0;
    for (uint i = 1; i < nb; i++) {
        if (i == s1 || i == s2) continue;
        double tc = hhs::pairStep(b, p, i, core), ts = 1e300, tp = 1e300; uint jp = 0;
        if (suns) ts = std::min(hhs::pairStep(b, p, i, s1), hhs::pairStep(b, p, i, s2));
        for (uint j = 1; j < nb; j++) if (j != i && j != s1 && j != s2) { const double t = hhs::pairStep(b, p, i, j); if (t < tp) { tp = t; jp = j; } }
        const double dt = 0.001;
        if (std::min({tc, ts, tp}) >= dt) continue;
        if (tc <= ts && tc <= tp) { byCore++; rSum += std::hypot(x[i], y[i]); rCount++; }
        else if (ts <= tp) bySuns++;
        else {
            byPart++;
            // free-fall or fly-by?
            const double dx = x[jp] - x[i], dy = y[jp] - y[i], r2 = dx * dx + dy * dy + p.eps2, r = std::sqrt(r2);
            const double tff = p.eta * std::sqrt(r2 * r / (m[i] + m[jp])) / std::sqrt(2.0);
            if (tff < dt) ffPart++; else fbPart++;
        }
    }
    std::printf("fast now (dt 0.001): because of the central mass %d (mean radius %.3f), the suns %d, another particle %d (free-fall %d, fly-by %d)\n",
                byCore, rCount ? rSum / rCount : 0, bySuns, byPart, ffPart, fbPart);
}
