#pragma once

#include "field.hpp"

namespace pic {

// Faraday update: dB/dt = -curl(E), Yee-symmetric two-point stencils.
// With 1D variation along x: dBx/dt = 0, dBy/dt = +dEz/dx (Ez at nodes,
// By at mid-cells -> centred at i+1/2), dBz/dt = -dEy/dx.
// The new B depends on E only, so B is updated in place. Bx is static in 1D
// (no y/z derivatives).
inline void faraday(Grid1D& g, double dt) {
    for (int i = 0; i < g.nx; ++i) {
        const size_t k = (size_t)i, kp = (size_t)g.wrap(i + 1);
        g.B[1][k] += dt * ((g.E[2][kp] - g.E[2][k]) / g.dx);
        g.B[2][k] -= dt * ((g.E[1][kp] - g.E[1][k]) / g.dx);
    }
}

}  // namespace pic
