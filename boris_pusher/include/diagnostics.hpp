#pragma once

#include <array>
#include <cmath>
#include <vector>

#include "field.hpp"
#include "particle.hpp"
#include "utils.hpp"

namespace pic {

// Conservation diagnostics, one row per call (every `stride` steps):
//   K     = sum 1/2 m w |v|^2                    ion kinetic energy
//   WdB   = sum |B - <B>|^2 / (2 mu0) dV         perturbation magnetic energy
//           (<B> is conserved by periodic Faraday, so the cross term with the
//           background vanishes and K + WdB is the energy that must stay put)
//   Ndep  = sum n dV                             deposited particle number
//   Wsum  = sum w                                what Ndep must equal
//   Bz_mean, max_divB (0 in 1D: Bx is static)
//   Px,Py,Pz = sum m w v                         total ion momentum
// Energies are per unit transverse area (1D).
// diag_row() computes the row.
inline std::array<double, 10> diag_row(const std::vector<MacroParticle>& ps,
                                       const Grid1D& g,
                                       const std::vector<double>& n,
                                       double dV, double divb, double t) {
    double K = 0.0, W = 0.0;
    Vec3 P{0, 0, 0};
    for (const auto& mp : ps) {
        K += 0.5 * mp.p.m * mp.w * norm2(mp.p.v);
        P += mp.p.v * (mp.p.m * mp.w);
    }
    double WdB = 0.0, bz_mean = 0.0;
    for (int c = 0; c < 3; ++c) {
        double mean = 0.0;
        for (double b : g.B[c]) mean += b;
        mean /= (double)g.B[c].size();
        if (c == 2) bz_mean = mean;
        for (double b : g.B[c]) WdB += (b - mean) * (b - mean);
    }
    WdB *= dV / (2.0 * MU0);
    double N = 0.0;
    for (double v : n) N += v * dV;
    for (const auto& mp : ps) W += mp.w;
    return {t, K, WdB, N, W, bz_mean, divb, P.x, P.y, P.z};
}

}  // namespace pic
