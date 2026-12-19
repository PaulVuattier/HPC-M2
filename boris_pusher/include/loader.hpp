#pragma once
// Particle loading from moment profiles: density n, bulk velocity v and
// temperature kT (J), each given per cell (value at the cell centre).
//
// In every cell, ppc macro-particles of one species (q, m) are placed:
//   weight    w = n * (cell volume) / ppc
//   position  uniform random in the cell, or evenly spaced (quiet start)
//   velocity  Maxwellian: v + sqrt(kT/m) * N(0,1) on each component
// Cells are indexed like the grid arrays: [i].
// The same seed always gives the same particles.

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "field.hpp"
#include "particle.hpp"

namespace pic {

// Velocity of one particle drawn from the Maxwellian of cell c.
inline Vec3 maxwellian(std::mt19937_64& rng, double m, const double* vx,
                       const double* vy, const double* vz, const double* kT,
                       size_t c) {
    std::normal_distribution<double> N(0.0, 1.0);
    const double vth = std::sqrt(kT[c] / m);
    const double a = N(rng), b = N(rng), d = N(rng);
    return {vx[c] + vth * a, vy[c] + vth * b, vz[c] + vth * d};
}

inline std::vector<MacroParticle> load_1d(const Grid1D& g, int ppc, double q,
                                          double m, const double* n,
                                          const double* vx, const double* vy,
                                          const double* vz, const double* kT,
                                          unsigned seed, bool quiet) {
    if (ppc < 1 || m <= 0) throw std::invalid_argument("need ppc >= 1, m > 0");
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    std::vector<MacroParticle> ps;
    ps.reserve((size_t)g.nx * (size_t)ppc);
    for (int i = 0; i < g.nx; ++i) {
        const size_t c = (size_t)i;
        for (int s = 0; s < ppc; ++s) {
            const double u = quiet ? (s + 0.5) / ppc : U(rng);
            MacroParticle mp;
            mp.p.q = q;
            mp.p.m = m;
            mp.p.x = {g.x0 + (i + u) * g.dx, 0.0, 0.0};
            mp.p.v = maxwellian(rng, m, vx, vy, vz, kT, c);
            mp.w = n[c] * g.dx / ppc;
            ps.push_back(mp);
        }
    }
    return ps;
}

}  // namespace pic
