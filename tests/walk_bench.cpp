// Per-body vs grouped tree walk: speed, and accuracy against direct sums.
#include "../src/integrator/hhs.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
typedef unsigned int uint;
int main() {
    const int n = 20000;
    std::vector<double> x, y, z, vx, vy, vz, m;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> U(0, 1);
    auto add = [&](double a, double b, double c, double d, double e) { x.push_back(a); y.push_back(b); z.push_back(0); vx.push_back(c); vy.push_back(d); vz.push_back(0); m.push_back(e); };
    add(0, 0, 0, 0, 1);
    for (int i = 1; i < n; i++) { double r; do { r = -std::log(U(rng) * U(rng)) / 3; } while (r > 1 || r < 0.04);
        const double th = 2 * M_PI * U(rng); add(r * std::cos(th), r * std::sin(th), -std::sin(th), std::cos(th), 1.0 / n); }
    hhs::Params<double> p; p.eps2 = 4e-4; p.eta = 0.05;
    hhs::Bodies<double> b{uint(n), x.data(), y.data(), z.data(), vx.data(), vy.data(), vz.data(), m.data()};
    static std::vector<char> mem(size_t(1) << 28);
    hhs::Arena ar{mem.data(), mem.size()};
    std::vector<uint> set(n); for (int i = 0; i < n; i++) set[i] = i;
    std::vector<double> ex(n), ey(n), ez(n), et(n), ax(n), ay(n), az(n), at(n);
    // exact accelerations and steps by direct sums
    for (int i = 0; i < n; i++) { et[i] = 1e300; for (int j = 0; j < n; j++) if (j != i) {
        const double dx = x[j] - x[i], dy = y[j] - y[i], r2 = dx * dx + dy * dy + p.eps2, s = m[j] / (r2 * std::sqrt(r2));
        ex[i] += dx * s; ey[i] += dy * s; et[i] = std::min(et[i], hhs::pairStep(b, p, i, j)); } }
    for (uint g : {1u, 8u, 16u, 32u, 64u}) {
        const auto t0 = std::chrono::steady_clock::now();
        double inter = 0;
        for (int rep = 0; rep < 3; rep++) inter = hhs::Tree<double>::compute(b, p, set.data(), n, 0.5, 8, ar, ax.data(), ay.data(), az.data(), at.data(), g);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 3;
        double num = 0, den = 0, worstStep = 1; int fastExact = 0, fastTree = 0;
        for (int i = 0; i < n; i++) { num += (ax[i] - ex[i]) * (ax[i] - ex[i]) + (ay[i] - ey[i]) * (ay[i] - ey[i]); den += ex[i] * ex[i] + ey[i] * ey[i];
            worstStep = std::min(worstStep, at[i] / et[i]); fastExact += et[i] < 0.001; fastTree += at[i] < 0.001; }
        if (g == 16) { int shown = 0;
            for (int i = 0; i < n && shown < 3; i++) if (et[i] < 0.001 && at[i] >= 0.001) {
                int jb = -1; double tb = 1e300; for (int j = 0; j < n; j++) if (j != i) { double t = hhs::pairStep(b, p, i, j); if (t < tb) { tb = t; jb = j; } }
                { const double dx = x[jb] - x[i], dy = y[jb] - y[i], dvx = vx[jb] - vx[i], dvy = vy[jb] - vy[i];
                  const double r2 = dx * dx + dy * dy + p.eps2, r = std::sqrt(r2), mu = m[i] + m[jb], dv2 = dvx * dvx + dvy * dvy;
                  const double vdotr2 = (dvx * dx + dvy * dy) / r2, xw = r * dv2 / mu;
                  std::printf("    r %.4f |dv| %.3e x %.3g vdotr2 %.3g  free-fall %.2e  fly-by raw %.2e\n", r, std::sqrt(dv2), xw, vdotr2,
                              p.eta * std::sqrt(r2 * r / mu) / std::sqrt(2.0), p.eta * r / std::sqrt(dv2)); }
                std::printf("  missed body %d: exact %.2e (partner %d, mass %.1e, distance %.4f), tree %.2e\n", i, et[i], jb, m[jb], std::hypot(x[i] - x[jb], y[i] - y[jb]), at[i]);
                shown++; } }
        std::printf("group %2u: %7.1f ms  %6.0f interactions/body  force error %.2e  steps: worst tree/exact %.2f, fast %d (exact %d)\n",
                    g, ms, inter / n, std::sqrt(num / den), worstStep, fastTree, fastExact);
    }
}
