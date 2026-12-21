// Reference for hhs_tests 8's suns: the two suns integrated with tiny steps (exact
// double sums) in the field of the same galaxy, frozen; or of a point mass.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
int main(int argc, char** argv) {
    const bool point = argc > 1;
    std::vector<double> gx, gy, gm;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> U(0, 1);
    std::normal_distribution<double> N(0, 1);
    gx.push_back(0); gy.push_back(0); gm.push_back(1);
    const int n = 20000;
    for (int i = 1; i < n; i++) {
        double r; do { r = -std::log(U(rng) * U(rng)) / 3; } while (r > 1 || r < 0.04);
        const double th = 2 * M_PI * U(rng);
        (void)N(rng); (void)N(rng); // keep the random sequence as in the test (velocities not needed)
        gx.push_back(r * std::cos(th)); gy.push_back(r * std::sin(th)); gm.push_back(1.0 / (n - 1));
    }
    if (point) { double M = 0; for (double m : gm) M += m; gx = {0}; gy = {0}; gm = {M}; }
    const double eps2 = 0.02 * 0.02, q = 0.01, a = (0.3 + q) / 2, v = std::sqrt(2 * (2 / 0.3 - 1 / a));
    double x[2] = {2.85, 3.15}, y[2] = {0, 0}, vx[2] = {0, 0}, vy[2] = {-v / 2, v / 2};
    auto pairE = [&] { const double dvx = vx[0] - vx[1], dvy = vy[0] - vy[1], dx = x[0] - x[1], dy = y[0] - y[1];
                       return 0.25 * (dvx * dvx + dvy * dvy) - 1 / std::sqrt(dx * dx + dy * dy + eps2); };
    auto acc = [&](double* ax, double* ay) {
        for (int s = 0; s < 2; s++) {
            ax[s] = ay[s] = 0;
            for (size_t j = 0; j < gm.size(); j++) {
                const double dx = gx[j] - x[s], dy = gy[j] - y[s], r2 = dx * dx + dy * dy + eps2, f = gm[j] / (r2 * std::sqrt(r2));
                ax[s] += dx * f; ay[s] += dy * f;
            }
            const double dx = x[1 - s] - x[s], dy = y[1 - s] - y[s], r2 = dx * dx + dy * dy + eps2, f = 1 / (r2 * std::sqrt(r2));
            ax[s] += dx * f; ay[s] += dy * f;
        }
    };
    const double E0 = pairE();
    const double dt = point ? 1e-6 : 1e-5;
    const long steps = std::lround(1 / dt);
    double ax[2], ay[2];
    acc(ax, ay);
    for (long k = 0; k < steps; k++) {
        for (int s = 0; s < 2; s++) { vx[s] += ax[s] * dt / 2; vy[s] += ay[s] * dt / 2; x[s] += vx[s] * dt; y[s] += vy[s] * dt; }
        acc(ax, ay);
        for (int s = 0; s < 2; s++) { vx[s] += ax[s] * dt / 2; vy[s] += ay[s] * dt / 2; }
    }
    std::printf("%s: suns' orbit energy change %+.3e (|%.2e|)\n", point ? "galaxy as a point mass, dt 1e-6" : "frozen galaxy (20000 particles), dt 1e-5", pairE() / E0 - 1, std::fabs(pairE() / E0 - 1));
}
