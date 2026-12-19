#pragma once

#include "field.hpp"
#include "utils.hpp"

namespace pic {

// Ampere: mu0*j = curl(B), centred back at the nodes.
// jx = 0 in 1D; jy = -dBz/dx / mu0; jz = +dBy/dx / mu0.
// By/Bz live at mid-cells, so (B[i]-B[i-1])/dx is centred at node i.
inline void ampere(const Grid1D& g, double* jx, double* jy, double* jz) {
    for (int i = 0; i < g.nx; ++i) {
        const int im = (i - 1 + g.nx) % g.nx;
        jx[i] = 0.0;
        jy[i] = -(g.B[2][(size_t)i] - g.B[2][(size_t)im]) / (g.dx * MU0);
        jz[i] = (g.B[1][(size_t)i] - g.B[1][(size_t)im]) / (g.dx * MU0);
    }
}

}  // namespace pic
