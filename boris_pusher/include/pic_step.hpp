#pragma once

#include <vector>

#include "ampere.hpp"
#include "boundary_conditions.hpp"
#include "faraday.hpp"
#include "moments.hpp"
#include "ohm.hpp"
#include "pusher.hpp"

namespace pic {

// One PIC step (course PDF section 3), as a sequence of phases:
//   1. push_particles: half-drift to r^{n+1/2}, gather E,B there
//      (Q(r) = sum Qij S(rp - rij), same S both directions), Boris
//      kick-rotate-kick (PDF section 4.4), half-drift to r^{n+1};
//   2. deposit: moments nij, vij (eq. 8-9) with linear CIC weights (eq. 10);
//   3. ampere: mu0 j = curl B, at the nodes;
//   4. ohm: E = -ve x B - grad(pe)/en, ve = vi - j/en, at the nodes, then
//      projected onto the Yee grid (ohm.hpp);
//   5. faraday: dB/dt = -curl E.
//
// The velocity update is boris_kick_rotate() of pusher.hpp, as in
// boris_push(); only the position update is split into two half-drifts
// around the gather (PDF eq. 15), and E, B come from the mesh instead of
// being uniform constants.

struct PicOpts {
    double kTe = 0.0;      // electron temperature (J); 0 = cold, no pres. term
    bool freeze_E = false; // skip Ohm update (prescribed-field tests)
    bool freeze_B = false; // skip Faraday update (prescribed-field tests)
    DepositOpts dep;       // particle shape (also used by the gather),
                           // charge weighting, smoothing (moments.hpp)
};

// --- phase 1: particle push -------------------------------------------------
inline void push_particles_1d(std::vector<MacroParticle>& ps, const Grid1D& g,
                              double dt, int shape = 1) {
    for (auto& mp : ps) {
        mp.p.x.x += mp.p.v.x * dt * 0.5; // r^{n+1/2}
        wrap_1d(mp, g);
        Vec3 E, B;
        gather_1d(g, mp.p.x.x, E, B, shape);
        boris_kick_rotate(mp.p, E, B, dt);
        mp.p.x.x += mp.p.v.x * dt * 0.5; // r^{n+1}
        wrap_1d(mp, g);
    }
}

// --- phases 3-4: E from the moments (Ampere, then Ohm) ----------------------
inline void solve_e_1d(Grid1D& g, const std::vector<double>& n,
                       const std::vector<double>& vx,
                       const std::vector<double>& vy,
                       const std::vector<double>& vz, double kTe) {
    std::vector<double> j[3];
    for (auto& c : j) c.resize((size_t)g.nx);
    ampere(g, j[0].data(), j[1].data(), j[2].data());
    ohm_1d(g, n, vx, vy, vz, j, kTe);
}

// --- one PIC step: 3-step iterated Crank-Nicolson (course notes section 7.3) --
// Computing E from the old B^n only would make the waves grow at every dt.
// ICN time-centres the field update with two predictions and one correction:
//   prediction 1: B_p1 = B^n - dt curl E^n,       E_p1 = Ohm(B_p1, N^n, u^n)
//                 (E,B)^{n+1/2} = average of n and p1; push from (r^n, v^n),
//                 deposit -> N^{n+1}, u^{n+1}
//   prediction 2: B_p2 = B^n - dt curl E^{n+1/2}, E_p2 = Ohm(B_p2, N^{n+1}, u^{n+1})
//                 (E,B)^{n+1/2} = average of n and p2; push again from
//                 (r^n, v^n) (these particles are kept), deposit
//   correction:   B^{n+1} = B^n - dt curl E^{n+1/2}, E^{n+1} = Ohm(B^{n+1}, N^{n+1}, u^{n+1})
// The moments n, vx, vy, vz are those of t^n on entry and of t^{n+1} on exit.
// Frozen fields: each Faraday (freeze_B) / Ohm (freeze_E) update is skipped;
// with both frozen, (E + E)/2 = E exactly and the step is a plain push in
// the fixed fields.

// out.E, out.B = (a + b) / 2, component by component (same Yee positions)
inline void average_fields(const Grid1D& a, const Grid1D& b, Grid1D& out) {
    for (int c = 0; c < 3; ++c)
        for (size_t k = 0; k < a.E[c].size(); ++k) {
            out.E[c][k] = 0.5 * (a.E[c][k] + b.E[c][k]);
            out.B[c][k] = 0.5 * (a.B[c][k] + b.B[c][k]);
        }
}

// dst.E = e.E, dst.B = b.B (E and B are arrays of 3 components)
inline void set_fields(Grid1D& dst, const Grid1D& e, const Grid1D& b) {
    for (int c = 0; c < 3; ++c) {
        dst.E[c] = e.E[c];
        dst.B[c] = b.B[c];
    }
}

// B <- B - dt curl E (Faraday), then E <- Ohm(B, moments): one field stage
inline void advance_fields(Grid1D& g, double dt, const PicOpts& opt, const std::vector<double>& n,
                           const std::vector<double>& vx, const std::vector<double>& vy,
                           const std::vector<double>& vz) {
    if (!opt.freeze_B) faraday(g, dt);
    if (!opt.freeze_E) solve_e_1d(g, n, vx, vy, vz, opt.kTe);
}

// Start of a run: moments of t = 0, then E^0 = Ohm(B^0, N^0,
// u^0) (unless E is frozen), so the first step starts from a consistent E
// and not from whatever E was set on the grid.
inline void init_fields(const std::vector<MacroParticle>& ps, Grid1D& g, const PicOpts& opt,
                        std::vector<double>& n, std::vector<double>& vx,
                        std::vector<double>& vy, std::vector<double>& vz) {
    deposit_1d(ps, g, n, vx, vy, vz, opt.dep);
    if (!opt.freeze_E) solve_e_1d(g, n, vx, vy, vz, opt.kTe);
}

inline void icn_step(std::vector<MacroParticle>& ps, Grid1D& g, double dt, const PicOpts& opt,
                     std::vector<double>& n, std::vector<double>& vx,
                     std::vector<double>& vy, std::vector<double>& vz) {
    Grid1D pred = g, half = g;                 // fields of a stage; their average with g
    std::vector<MacroParticle> moved;

    // prediction 1: fields from E^n, moments of t^n
    advance_fields(pred, dt, opt, n, vx, vy, vz);
    average_fields(g, pred, half);
    moved = ps;
    push_particles_1d(moved, half, dt, opt.dep.shape);
    deposit_1d(moved, g, n, vx, vy, vz, opt.dep);     // N^{n+1}, u^{n+1}

    // prediction 2: restart from B^n with E^{n+1/2}, moments of t^{n+1}
    set_fields(pred, half, g);
    advance_fields(pred, dt, opt, n, vx, vy, vz);
    average_fields(g, pred, half);
    moved = ps;
    push_particles_1d(moved, half, dt, opt.dep.shape);
    deposit_1d(moved, g, n, vx, vy, vz, opt.dep);

    // correction: B^{n+1} from B^n with the latest E^{n+1/2}, then E^{n+1}
    set_fields(pred, half, g);
    advance_fields(pred, dt, opt, n, vx, vy, vz);
    set_fields(g, pred, pred);
    ps = std::move(moved);
}

}  // namespace pic
