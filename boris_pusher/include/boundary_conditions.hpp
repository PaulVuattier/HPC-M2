#pragma once

#include <cmath>

#include "field.hpp"
#include "particle.hpp"

namespace pic {

// Periodic particle wrap into the domain.
inline void wrap_1d(MacroParticle& mp, const Grid1D& g) {
    const double L = g.nx * g.dx;
    double u = mp.p.x.x - g.x0;
    u -= std::floor(u / L) * L;
    mp.p.x.x = g.x0 + u;
}

}  // namespace pic
