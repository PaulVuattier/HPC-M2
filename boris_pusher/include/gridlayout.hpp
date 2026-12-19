#pragma once
// Grid layout: 1D Yee staggering (fields vary along x) with periodic BC.
//
// Mathematical layout (course PDF section 5), cell size dx:
//   nodes i        : Ey, Ez, Bx   (mathematical x_i)
//   mid-cells      : Ex, By, Bz   (mathematical x_{i+1/2})
//
// Storage: every component is one flat array indexed [i]. The half-offset
// is a PROPERTY of the component, not of the index (PDF section 5.4). The
// gather reads it from offset_x_1d below; the curl stencils (faraday.hpp,
// ampere.hpp) are the one-cell differences centred on these same
// positions. Field updates use periodic wrapping.

#include <cmath>

namespace pic {

// Which edge of the Yee cell a component lives on (in units of cells).
inline double offset_x_1d(bool is_e, int comp) {
    // comp: 0=x, 1=y, 2=z. E and B are swapped in 1D (see header comment):
    // Ex, By, Bz at mid-cells; Ey, Ez, Bx on the nodes.
    return ((comp == 0) == is_e) ? 0.5 : 0.0;
}

// --- linear CIC (order-1 B-spline, PDF eq. 10) -----------------------------
// Node index + local coordinate for one dimension.
inline void cic_1d(double x, double x0, double dx, int n, int& i0,
                   double& fx) {
    double u = (x - x0) / dx;
    // Periodic wrap into [0, n).
    u -= std::floor(u / n) * n;
    int i = (int)std::floor(u);
    fx = u - i;
    i0 = ((i % n) + n) % n;
}

// --- particle shape (deposit and gather) -----------------------------------
// order 1: linear, CIC (2 nodes, the weights of cic_1d)
// order 2: quadratic B-spline, TSC (3 nodes around the nearest one,
//          smoother: less noise, more smoothing of short waves)
// Gives the first node i0 and the weights w[0 .. count-1] of nodes
// i0, i0+1, ... (to be wrapped mod n by the caller); they sum to 1.
// Returns the number of nodes. For order 1 the arithmetic is exactly that of
// cic_1d, so results with the default shape are unchanged.
inline int shape_1d(double x, double x0, double dx, int n, int order, int& i0,
                    double w[3]) {
    if (order == 2) {
        double u = (x - x0) / dx;
        u -= std::floor(u / n) * n;
        const int j = (int)std::floor(u + 0.5);   // nearest node
        const double d = u - j;                   // in [-1/2, 1/2)
        w[0] = 0.5 * (0.5 - d) * (0.5 - d);
        w[1] = 0.75 - d * d;
        w[2] = 0.5 * (0.5 + d) * (0.5 + d);
        i0 = (((j - 1) % n) + n) % n;
        return 3;
    }
    double f;
    cic_1d(x, x0, dx, n, i0, f);
    w[0] = 1 - f;
    w[1] = f;
    return 2;
}

}  // namespace pic
