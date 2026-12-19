#pragma once

#include <vector>

#include "field.hpp"
#include "gridlayout.hpp"
#include "particle.hpp"

// Non-relativistic Boris pusher (header-only).
//
// Solves m dv/dt = q (E + v x B) with a leapfrog stagger:
//   given x_n and v_{n-1/2}, one call advances to x_{n+1}, v_{n+1/2}.
// The magnetic rotation is time-reversible and preserves |v| exactly
// when E = 0 (pure rotation, no secular energy drift).

// Boris velocity update, no position change: half electric kick, magnetic
// rotation, half electric kick. The PIC step uses it alone, to split the
// drift in two halves around the gather.
inline void boris_kick_rotate(Particle& p, const Vec3& E, const Vec3& B,
                              double dt) {
    const double h = (p.q / p.m) * dt * 0.5;

    // 1) First half electric kick.
    Vec3 v_minus = p.v + E * h;

    // 2) Magnetic rotation.
    Vec3 t = B * h;  // t = (q/m) B dt/2 ; safe when B = 0 (t = 0).
    Vec3 v_prime = v_minus + cross(v_minus, t);
    Vec3 s = t * (2.0 / (1.0 + norm2(t)));
    Vec3 v_plus = v_minus + cross(v_prime, s);

    // 3) Second half electric kick.
    p.v = v_plus + E * h;
}

// Advance one particle by dt through uniform E, B over the step: velocity
// update, then drift with the new velocity.
inline void boris_push(Particle& p, const Vec3& E, const Vec3& B, double dt) {
    boris_kick_rotate(p, E, B, dt);
    p.x += p.v * dt;
}

// Advance a whole particle array by dt (serial loop; each particle is
// independent, so this loop is the future OpenMP/GPU parallelization point).
//
// That independence is the contract: pushing the array must be identical to
// pushing each particle on its own, bitwise.
inline void boris_push_array(std::vector<Particle>& ps, const Vec3& E,
                             const Vec3& B, double dt) {
    for (auto& p : ps) boris_push(p, E, B, dt);
}

namespace pic {

// --- gather ----------------------------------------------------------------
// Interpolate the grid at a particle with the same shape as the deposit
// (shape 1 = CIC, 2 = TSC, gridlayout.hpp shape_1d), each component from its
// own half-cell offset. With shape 1 the sums are exactly those of the
// original CIC gather.

// one component f of a 1D grid at x, offset ox (cells)
inline double gather_comp_1d(const Grid1D& g, const std::vector<double>& f,
                             double x, double ox, int shape) {
    int i0;
    double S[3];
    const int ns = shape_1d(x - ox * g.dx, g.x0, g.dx, g.nx, shape, i0, S);
    double acc = 0.0;
    for (int a = 0; a < ns; ++a) acc += f[(size_t)((i0 + a) % g.nx)] * S[a];
    return acc;
}

inline void gather_1d(const Grid1D& g, double x, Vec3& E, Vec3& B, int shape = 1) {
    double ev[3] = {0, 0, 0}, bv[3] = {0, 0, 0};
    for (int c = 0; c < 3; ++c) {
        // Each component with its own 1D Yee offset: Ex, By, Bz at
        // mid-cells, Ey, Ez, Bx on the nodes.
        ev[c] = gather_comp_1d(g, g.E[c], x, offset_x_1d(true, c), shape);
        bv[c] = gather_comp_1d(g, g.B[c], x, offset_x_1d(false, c), shape);
    }
    E = {ev[0], ev[1], ev[2]};
    B = {bv[0], bv[1], bv[2]};
}

}  // namespace pic
