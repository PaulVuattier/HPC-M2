#pragma once
// E and B storage on the 1D Yee grid (layout in gridlayout.hpp).

#include <cmath>
#include <stdexcept>
#include <vector>

#include "gridlayout.hpp"
#include "vecfield.hpp"

namespace pic {

struct Grid1D {
    int nx = 0;
    double dx = 1.0, x0 = 0.0;
    // one array per component: E[c][i], B[c][i], c = 0, 1, 2 (x, y, z)
    std::vector<double> E[3], B[3];

    Grid1D() = default;
    Grid1D(int nx_, double dx_, double x0_ = 0.0) { init(nx_, dx_, x0_); }

    void init(int nx_, double dx_, double x0_ = 0.0) {
        if (nx_ < 1 || !(dx_ > 0)) throw std::invalid_argument("grid: need nx >= 1, dx > 0");
        nx = nx_;
        dx = dx_;
        x0 = x0_;
        for (int c = 0; c < 3; ++c) {
            E[c].assign((size_t)nx, 0.0);
            B[c].assign((size_t)nx, 0.0);
        }
    }

    int wrap(int i) const {
        i %= nx;
        return i < 0 ? i + nx : i;
    }

    void set_uniform(const Vec3& e, const Vec3& b) {
        const double ev[3] = {e.x, e.y, e.z}, bv[3] = {b.x, b.y, b.z};
        for (int c = 0; c < 3; ++c)
            for (int i = 0; i < nx; ++i) {
                E[c][(size_t)i] = ev[c];
                B[c][(size_t)i] = bv[c];
            }
    }

    // Sine field used by the solver tests: Ez(x) = a*sin(k*x) at nodes,
    // Ex = Ey = 0, B unchanged. Analytic curl: dEz/dx = a*k*cos(k*x).
    void set_sine_ez(double a, double k) {
        for (int i = 0; i < nx; ++i) {
            const double x = x0 + i * dx;
            E[0][(size_t)i] = 0.0;
            E[1][(size_t)i] = 0.0;
            E[2][(size_t)i] = a * std::sin(k * x);
        }
    }

    // Sine Ex(x) = a*sin(k*x) at mid-cells (gather-convergence tests: the
    // 1D mover drifts along x, so only Ex does work on it). B unchanged.
    void set_sine_ex(double a, double k) {
        for (int i = 0; i < nx; ++i) {
            const double xm = x0 + (i + 0.5) * dx;
            E[0][(size_t)i] = a * std::sin(k * xm);
            E[1][(size_t)i] = 0.0;
            E[2][(size_t)i] = 0.0;
        }
    }
};

}  // namespace pic
