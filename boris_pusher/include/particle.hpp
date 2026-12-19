#pragma once

#include "vecfield.hpp"

struct Particle {
    Vec3 x;       // position
    Vec3 v;       // velocity (staggered by half step in leapfrog sense)
    double q = 1.0;
    double m = 1.0;
};

namespace pic {

// Particle with a macro weight w (number of real ions it stands for).
struct MacroParticle {
    Particle p;     // q, m, x, v (same meaning as Particle)
    double w = 1.0; // statistical weight
};

}  // namespace pic
