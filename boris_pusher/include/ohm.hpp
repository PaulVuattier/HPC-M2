#pragma once

#include <algorithm>
#include <vector>

#include "field.hpp"
#include "utils.hpp"
#include "vecfield.hpp"

namespace pic {

// --- projections between the Yee positions and the nodes --------------------
// Ohm's law is evaluated at the nodes, where n, vi (deposit) and j (Ampere)
// live. B must be brought to the node first; the node values of E are then
// moved back to their Yee positions (gridlayout.hpp). Both are linear
// averages, so uniform fields are kept exactly.

// B at node i (1D): Bx is on the node, By and Bz average the two mid-cells.
inline Vec3 b_at_node(const Grid1D& g, int i) {
    const size_t k = (size_t)i;
    const size_t im = (size_t)((i - 1 + g.nx) % g.nx);
    return {g.B[0][k], 0.5 * (g.B[1][k] + g.B[1][im]),
            0.5 * (g.B[2][k] + g.B[2][im])};
}

// Node-centred E -> Yee positions (1D): Ey, Ez stay on the nodes, Ex moves
// to the mid-cells as the average of its two nodes.
inline void project_e(Grid1D& g, const std::vector<double> en[3]) {
    for (int i = 0; i < g.nx; ++i) {
        const size_t k = (size_t)i, kp = (size_t)((i + 1) % g.nx);
        g.E[0][k] = 0.5 * (en[0][k] + en[0][kp]);
        g.E[1][k] = en[1][k];
        g.E[2][k] = en[2][k];
    }
}

// --- generalized Ohm law (hybrid closure, isothermal electrons) ------------
// E = -ve x B - grad(pe)/(e n), ve = vi - j/(e n), pe = n kTe.
// n, vi: deposited ion moments; j: current from ampere() (all at the nodes).
// grad(pe) is a centred difference; n is floored to keep empty cells sane.
// The me*dve/dt inertia term is dropped (documented v1 simplification).
//
// Vacuum treatment: ve = vi - j/(e n) divides by the density, so near-empty
// cells would produce astronomic E and blow up in a few steps (the classic
// hybrid-PIC vacuum problem). Floor n at 2% of the global mean density — a
// standard cheap remedy; a resistive or masked-vacuum Ohm law is the usual
// next step.
inline double density_floor(const std::vector<double>& n, double dV) {
    double mean = 0.0;
    for (double v : n) mean += v;
    mean /= (double)n.size();
    return std::max(0.02 * mean, 1e-30 / dV);
}

// -ve x B at one node: electron velocity from vi and j, with B at the node.
inline Vec3 ve_cross_b(const Vec3& vi, const Vec3& j, double nn, const Vec3& b) {
    const double vex = vi.x - j.x / (ELEM * nn);
    const double vey = vi.y - j.y / (ELEM * nn);
    const double vez = vi.z - j.z / (ELEM * nn);
    return {-(vey * b.z - vez * b.y), -(vez * b.x - vex * b.z),
            -(vex * b.y - vey * b.x)};
}

// E at the nodes from Ohm's law (1D), then projected onto the Yee grid.
inline void ohm_1d(Grid1D& g, const std::vector<double>& n,
                   const std::vector<double>& vx,
                   const std::vector<double>& vy,
                   const std::vector<double>& vz,
                   const std::vector<double> j[3], double kTe) {
    const double nfloor = density_floor(n, g.dx);
    std::vector<double> en[3];
    for (auto& e : en) e.resize((size_t)g.nx);
    for (int i = 0; i < g.nx; ++i) {
        const size_t k = (size_t)i;
        const double nn = std::max(n[k], nfloor);
        Vec3 e = ve_cross_b({vx[k], vy[k], vz[k]}, {j[0][k], j[1][k], j[2][k]},
                            nn, b_at_node(g, i));
        // -grad(pe)/(e n), pe = n kTe, centred at the node.
        const int im = (i - 1 + g.nx) % g.nx, ip = (i + 1) % g.nx;
        const double dndx =
            (std::max(n[(size_t)ip], 0.0) - std::max(n[(size_t)im], 0.0)) /
            (2 * g.dx);
        e.x += -(kTe / ELEM) * dndx / nn;
        en[0][k] = e.x;
        en[1][k] = e.y;
        en[2][k] = e.z;
    }
    project_e(g, en);
}

}  // namespace pic
