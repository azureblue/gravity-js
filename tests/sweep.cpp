// Parameter study for the HHS integrator: accuracy parameter eta vs error and cost,
// and whether the error of an eccentric orbit grows over time (secular drift).
#include "../src/integrator/hhs.hpp"
#include <cmath>
#include <cstdio>
#include <vector>
typedef unsigned int uint;
struct Sys {
    std::vector<double> x, y, z, vx, vy, vz, m;
    hhs::Params<double> p;
    hhs::Bodies<double> view() { return {uint(m.size()), x.data(), y.data(), z.data(), vx.data(), vy.data(), vz.data(), m.data()}; }
    void add(double a, double b, double c, double d, double e) { x.push_back(a); y.push_back(b); z.push_back(0); vx.push_back(c); vy.push_back(d); vz.push_back(0); m.push_back(e); }
    double energy() {
        double e = 0;
        for (size_t i = 0; i < m.size(); i++) {
            e += 0.5 * m[i] * (vx[i] * vx[i] + vy[i] * vy[i]);
            for (size_t j = i + 1; j < m.size(); j++) e -= m[i] * m[j] / std::sqrt((x[j] - x[i]) * (x[j] - x[i]) + (y[j] - y[i]) * (y[j] - y[i]) + p.eps2);
        }
        return e;
    }
};
int main() {
    std::printf("Two suns, close pass q = 0.001 (eps 1e-5), base dt 0.002:\n");
    for (double eta : {0.03, 0.01, 0.003}) {
        Sys s; s.p.eps2 = 1e-10; s.p.eta = eta;
        const double q = 0.001, a = (1 + q) / 2, v = std::sqrt(2 * (2 - 1 / a));
        s.add(-0.5, 0, 0, -v / 2, 1); s.add(0.5, 0, 0, v / 2, 1);
        auto b = s.view(); std::vector<uint> sc(hhs::scratchSize(2, 40)); std::vector<double> tau(2);
        hhs::Integrator<double> in(b, s.p, sc.data(), tau.data());
        const double E0 = s.energy(), T = 1.05 * 2 * M_PI * std::sqrt(a * a * a / 2);
        for (long k = 0; k < std::lround(T / 0.002); k++) in.step(0.002);
        std::printf("  eta %-6g |dE/E| %.2e  pair kicks %.3g  deepest %u\n", eta, std::fabs(s.energy() / E0 - 1), in.stats.kicks, in.stats.deepest);
    }
    std::printf("\nPlanet on e = 0.9 orbit, base dt 0.05: |dE/E| after 10 / 100 / 1000 / 10000 orbits\n");
    for (double eta : {0.03, 0.01, 0.003}) {
        Sys s; s.p.eta = eta;
        const double ra = 1.9, a = 1, v = std::sqrt(1.001 * (2 / ra - 1 / a));
        s.add(0, 0, 0, -1e-3 * v / 1.001, 1); s.add(ra, 0, 0, v * (1 - 1e-3 / 1.001), 1e-3);
        auto b = s.view(); std::vector<uint> sc(hhs::scratchSize(2, 40)); std::vector<double> tau(2);
        hhs::Integrator<double> in(b, s.p, sc.data(), tau.data());
        const double E0 = s.energy(), P = 2 * M_PI / std::sqrt(1.001);
        std::printf("  eta %-6g", eta);
        double t = 0;
        for (int orbits : {10, 100, 1000, 10000}) {
            while (t < orbits * P) { in.step(0.05); t += 0.05; }
            std::printf("  %.2e", std::fabs(s.energy() / E0 - 1));
        }
        std::printf("   pair kicks %.3g\n", in.stats.kicks);
    }
}
