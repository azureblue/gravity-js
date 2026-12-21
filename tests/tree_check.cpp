// Checks of the tree solver: branch-free pair step vs the original, and the
// grouped walk vs the per-body walk vs direct sums (accelerations, pair steps,
// time).
#include "../src/integrator/hhs.hpp"
#include <atomic>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
typedef unsigned int uint;

int main() {
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> U(-1, 1);
    // 1. pair step: branch-free vs branching, random pairs incl. degenerate ones
    {
        hhs::Params<double> p; p.eps2 = 1e-6;
        double maxRel = 0; int mismatches = 0;
        for (int t = 0; t < 1000000; t++) {
            double v[8];
            for (double& q : v) q = U(rng) * std::pow(10.0, 3 * U(rng));
            if (t % 7 == 0) v[3] = v[4] = v[5] = 0;  // no relative velocity
            if (t % 11 == 0) v[6] = 0;               // massless pair
            v[6] = std::fabs(v[6]);
            v[7] = v[6] * v[6] * std::fabs(U(rng)) / 4; // mass product (<= msum^2 / 4)
            p.budget = t % 3 == 0 ? 0 : std::pow(10.0, 6 * U(rng)); // energy budget: off, or anything
            const double a = hhs::pairStepRaw(p, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], p.eps2);
            const double b = hhs::pairStepBranchless(p, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], p.eps2);
            const double rel = (a >= 1e29 && b >= 1e29) ? 0 : std::fabs(a / b - 1);
            if (!(rel < 1e-12)) mismatches++;
            if (rel == rel) maxRel = std::max(maxRel, rel);
        }
        p.budget = 0;
        std::printf("pair step, branch-free vs original, 1e6 random pairs (2/3 with an energy budget): %d mismatches, max relative difference %.1e\n", mismatches, maxRel);
    }
    // 2. tree walks vs direct sums on a clustered distribution
    for (int n : {2000, 20000}) {
        std::vector<double> x, y, z, vx, vy, vz, m;
        std::normal_distribution<double> Ng(0, 1);
        for (int i = 0; i < n; i++) {
            const int c = i % 4;
            const double r = 0.3 * std::pow(std::fabs(Ng(rng)), 2);
            const double th = 2 * M_PI * (U(rng) + 1) / 2;
            x.push_back(c * 0.7 - 1 + r * std::cos(th)); y.push_back((c % 2) * 0.6 + r * std::sin(th)); z.push_back(0);
            vx.push_back(0.3 * Ng(rng)); vy.push_back(0.3 * Ng(rng)); vz.push_back(0);
            m.push_back((0.5 + (U(rng) + 1) / 2) / n);
        }
        hhs::Bodies<double> b{uint(n), x.data(), y.data(), z.data(), vx.data(), vy.data(), vz.data(), m.data()};
        hhs::Params<double> p; p.eps2 = 1e-6; p.eta = 0.05;
        static std::vector<char> mem(size_t(1) << 28);
        hhs::Arena ar{mem.data(), mem.size()};
        std::vector<uint> set(n);
        for (int i = 0; i < n; i++) set[i] = i;
        // direct reference (accelerations and exact per-body shortest steps)
        std::vector<double> dax(n), day(n), dtau(n, 1e300);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) if (j != i) {
                const double dx = x[j] - x[i], dy = y[j] - y[i], r2 = dx * dx + dy * dy + p.eps2, s = m[j] / (r2 * std::sqrt(r2));
                dax[i] += dx * s; day[i] += dy * s;
                dtau[i] = std::min(dtau[i], hhs::pairStep(b, p, i, j));
            }
        // 3. slow-on-fast (fast members' masses zeroed, only their groups walk):
        //    fast = the bodies with exact step < 0.001, as the integrator would split.
        {
            p.groupSize = 32;
            std::vector<unsigned char> fast(n);
            std::vector<double> m0(m);
            int nf = 0;
            for (int i = 0; i < n; i++) { fast[i] = dtau[i] < 0.001; nf += fast[i]; if (fast[i]) m0[i] = 0; }
            hhs::Bodies<double> b0{uint(n), x.data(), y.data(), z.data(), vx.data(), vy.data(), vz.data(), m0.data()};
            std::vector<double> ax(n), ay(n), az(n), tau(n);
            const auto t0 = std::chrono::steady_clock::now();
            const double inter = hhs::Tree<double>::compute(b0, p, set.data(), n, 0.5, 8, ar, ax.data(), ay.data(), az.data(), tau.data(), 0, fast.data());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double num = 0, den = 0, denFull = 0, worst = 0;
            for (int i = 0; i < n; i++) {
                if (!fast[i]) continue;
                double ex = 0, ey = 0;
                for (int j = 0; j < n; j++) if (!fast[j]) {
                    const double dx = x[j] - x[i], dy = y[j] - y[i], r2 = dx * dx + dy * dy + p.eps2, s = m[j] / (r2 * std::sqrt(r2));
                    ex += dx * s; ey += dy * s;
                }
                const double e2 = std::pow(ax[i] - ex, 2) + std::pow(ay[i] - ey, 2);
                num += e2; den += ex * ex + ey * ey; denFull += dax[i] * dax[i] + day[i] * day[i];
                worst = std::max(worst, std::sqrt(e2 / (ex * ex + ey * ey)));
            }
            // isolation: (a) targets only, no zeroed masses, vs the full direct force
            {
                std::vector<double> bx(n), by(n), bz(n), bt(n);
                hhs::Tree<double>::compute(b, p, set.data(), n, 0.5, 8, ar, bx.data(), by.data(), bz.data(), bt.data(), 0, fast.data());
                double nu = 0, de = 0;
                for (int i = 0; i < n; i++) if (fast[i]) { nu += std::pow(bx[i] - dax[i], 2) + std::pow(by[i] - day[i], 2); de += dax[i] * dax[i] + day[i] * day[i]; }
                std::printf("   (a) fast targets only, masses kept: rms error %.2e of the full force\n", std::sqrt(nu / de));
                hhs::Tree<double>::compute(b0, p, set.data(), n, 0.5, 8, ar, bx.data(), by.data(), bz.data(), bt.data(), 0);
                nu = 0;
                for (int i = 0; i < n; i++) if (fast[i]) nu += std::pow(bx[i] - ax[i], 2) + std::pow(by[i] - ay[i], 2);
                std::printf("   (b) masses zeroed, all targets: differs from the masked walk by %.2e (rms, of the slow-only force)\n", std::sqrt(nu / den));
            }
            std::printf("n = %5d, slow-on-fast (%d fast): rms error %.2e of the slow-only force (worst %.2e), %.2e of the full force, %6.1f ms, %.3g interactions\n",
                        n, nf, std::sqrt(num / den), worst, std::sqrt(num / denFull), ms, inter);
        }
        // 4. the grouped walk on 4 threads (hhs::parallel, std::thread here): bit-identical results?
        {
            p.groupSize = 32;
            std::vector<double> a1(n), b1(n), c1(n), t1(n), a2(n), b2(n), c2(n), t2(n);
            hhs::Tree<double>::compute(b, p, set.data(), n, 0.5, 8, ar, a1.data(), b1.data(), c1.data(), t1.data(), 0.001);
            hhs::parallel.threads = 4;
            hhs::parallel.run = [](uint jobs, void (*fn)(void*, uint, uint), void* ctx) {
                std::atomic<uint> next{0};
                std::vector<std::thread> ts;
                for (uint t = 0; t < hhs::parallel.threads; t++)
                    ts.emplace_back([&, t] { for (uint j; (j = next.fetch_add(1)) < jobs;) fn(ctx, j, t); });
                for (auto& t : ts) t.join();
            };
            const auto t0 = std::chrono::steady_clock::now();
            hhs::Tree<double>::compute(b, p, set.data(), n, 0.5, 8, ar, a2.data(), b2.data(), c2.data(), t2.data(), 0.001);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            hhs::parallel = {};
            int diff = 0;
            for (int i = 0; i < n; i++) diff += a1[i] != a2[i] || b1[i] != b2[i] || t1[i] != t2[i];
            std::printf("n = %5d, grouped walk on 4 threads: %d bodies differ from 1 thread, %.1f ms\n", n, diff, ms);
        }
        for (uint group : {1u, 32u}) {
            p.groupSize = group;
            std::vector<double> ax(n), ay(n), az(n), tau(n);
            const auto t0 = std::chrono::steady_clock::now();
            double inter = 0;
            const double need = 0.001; // the level's dt: only steps below it must be exact
            for (int rep = 0; rep < 3; rep++) inter = hhs::Tree<double>::compute(b, p, set.data(), n, 0.5, 8, ar, ax.data(), ay.data(), az.data(), tau.data(), need);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 3;
            double num = 0, den = 0; int tauLonger = 0, fastExact = 0; double tauRatio = 0;
            for (int i = 0; i < n; i++) {
                num += std::pow(ax[i] - dax[i], 2) + std::pow(ay[i] - day[i], 2); den += dax[i] * dax[i] + day[i] * day[i];
                // the tree must not miss a pair faster than `need`: no body fast in truth may look slow
                if (dtau[i] < need && !(tau[i] < need)) tauLonger++;
                if (dtau[i] < need) { tauRatio += tau[i] / dtau[i]; fastExact++; }
            }
            std::printf("n = %5d, %-17s: rms force error %.2e, %6.1f ms, %.3g interactions, fast (step < %g): %d exact, missed %d, mean step/exact %.3f\n",
                        n, group == 1 ? "per-body walk" : "grouped walk (32)", std::sqrt(num / den), ms, inter, need, fastExact, tauLonger, fastExact ? tauRatio / fastExact : 0);
        }
    }
}
