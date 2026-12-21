// How many bodies does HHS put into fast sets in a galaxy-like disk, where
// encounters between light softened particles don't matter dynamically?
#include "../src/integrator/hhs.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
typedef unsigned int uint;
int main() {
    const int n = 2000;
    std::vector<double> x, y, z, vx, vy, vz, m;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> U(0, 1);
    std::normal_distribution<double> N(0, 1);
    auto add = [&](double a, double b, double c, double d, double e) { x.push_back(a); y.push_back(b); z.push_back(0); vx.push_back(c); vy.push_back(d); vz.push_back(0); m.push_back(e); };
    add(0, 0, 0, 0, 1);
    const double eps = 0.02;
    for (int i = 1; i < n; i++) { // exponential disk, R = 1, disk mass 1, circular + 6% dispersion
        double r; do { r = -std::log(U(rng) * U(rng)) / 3; } while (r > 1 || r < 0.04);
        const double th = 2 * M_PI * U(rng), menc = 1 + (1 - (1 + 3 * r) * std::exp(-3 * r)) / (1 - 4 * std::exp(-3.0));
        const double v = std::sqrt(menc * r * r / std::pow(r * r + eps * eps, 1.5));
        add(r * std::cos(th), r * std::sin(th), -std::sin(th) * v + 0.06 * v * N(rng), std::cos(th) * v + 0.06 * v * N(rng), 1.0 / (n - 1));
    }
    hhs::Params<double> p; p.eps2 = eps * eps;
    hhs::Bodies<double> b{uint(n), x.data(), y.data(), z.data(), vx.data(), vy.data(), vz.data(), m.data()};
    const double dt = 0.001;
    for (double eta : {0.01, 0.02, 0.05, 0.1}) {
        p.eta = eta;
        int fast = 0, fastCore = 0, fastPair = 0;
        for (int i = 1; i < n; i++) {
            double tCore = hhs::pairStep(b, p, i, 0), tPair = 1e300;
            for (int j = 1; j < n; j++) if (j != i) tPair = std::min(tPair, hhs::pairStep(b, p, i, j));
            fast += std::min(tCore, tPair) < dt; fastCore += tCore < dt; fastPair += tPair < dt;
        }
        std::printf("eta %-5g: fast %4d (%2.0f%%)   because of the central mass %4d   because of another particle %4d\n",
                    eta, fast, 100.0 * fast / (n - 1), fastCore, fastPair);
    }
}
