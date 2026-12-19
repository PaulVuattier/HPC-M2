#pragma once

#include <vector>

#include "field.hpp"
#include "gridlayout.hpp"
#include "particle.hpp"
#include "utils.hpp"

namespace pic {

// How the particles are summed onto the nodes (run files: deposit section):
//   shape   1 = linear CIC (2 nodes per direction), 2 = quadratic TSC (3);
//           the gather uses the same shape (pusher.hpp), so that a particle
//           does not push on itself
//   charge  false: n = sum w S / dV counts particles and u is their mean
//           velocity; true: n = sum (q/e) w S / dV is the electron density
//           of quasi-neutrality and u = sum q w v S / sum q w S the
//           charge-weighted velocity (right for ions of any charge Z e)
//   smooth  passes of the 1-2-1 binomial filter on n and on the flux n u
//           (then u = flux / n): less noise, short waves damped by
//           cos^2(k dx / 2) per pass; the total is kept
// The defaults reproduce the original deposit bit for bit.
struct DepositOpts {
    int shape = 1;
    bool charge = false;
    int smooth = 0;
};

// One 1-2-1 pass, periodic.
inline void binomial_pass(std::vector<double>& f) {
    const size_t n = f.size();
    std::vector<double> out(n);
    for (size_t i = 0; i < n; ++i)
        out[i] = 0.25 * f[(i + n - 1) % n] + 0.5 * f[i] + 0.25 * f[(i + 1) % n];
    f.swap(out);
}

inline void smooth_moments(std::vector<double>* f[4], int passes) {
    for (int p = 0; p < passes; ++p)
        for (int k = 0; k < 4; ++k) binomial_pass(*f[k]);
}

// --- deposit ---------------------------------------------------------------
// 1D: n[i] (density), vi (bulk velocity) at nodes.
inline void deposit_1d(const std::vector<MacroParticle>& ps, const Grid1D& g,
                       std::vector<double>& n, std::vector<double>& vx,
                       std::vector<double>& vy, std::vector<double>& vz,
                       const DepositOpts& o = DepositOpts()) {
    const double dV = g.dx;
    n.assign((size_t)g.nx, 0.0);
    vx.assign((size_t)g.nx, 0.0);
    vy.assign((size_t)g.nx, 0.0);
    vz.assign((size_t)g.nx, 0.0);
    for (const auto& mp : ps) {
        int i0;
        double S[3];
        const int ns = shape_1d(mp.p.x.x, g.x0, g.dx, g.nx, o.shape, i0, S);
        const double w = o.charge ? mp.w * (mp.p.q / ELEM) : mp.w;
        for (int a = 0; a < ns; ++a) {
            const size_t i = (size_t)((i0 + a) % g.nx);
            const double wa = w * S[a];
            n[i] += wa / dV;
            vx[i] += mp.p.v.x * wa / dV;
            vy[i] += mp.p.v.y * wa / dV;
            vz[i] += mp.p.v.z * wa / dV;
        }
    }
    std::vector<double>* f[4] = {&n, &vx, &vy, &vz};
    smooth_moments(f, o.smooth);
    // u = flux / n; where n <= 0 (no particle, or opposite charges cancelling
    // with weight: charge) the velocity is undefined: set it to 0
    for (size_t i = 0; i < n.size(); ++i) {
        if (n[i] > 0) {
            vx[i] /= n[i];
            vy[i] /= n[i];
            vz[i] /= n[i];
        } else {
            vx[i] = vy[i] = vz[i] = 0.0;
        }
    }
}

// Temperature kT (J) at the nodes, from the spread of the velocities around
// the bulk velocity (vx, vy, vz from deposit_1d), with the same CIC
// weights:  kT = sum W m |v - u|^2 / (3 sum W),  W = w * S(x - x_node).
// Nodes without particles get kT = 0.
inline void deposit_temperature_1d(const std::vector<MacroParticle>& ps,
                                   const Grid1D& g,
                                   const std::vector<double>& vx,
                                   const std::vector<double>& vy,
                                   const std::vector<double>& vz,
                                   std::vector<double>& kT, int shape = 1) {
    std::vector<double> wsum((size_t)g.nx, 0.0);
    kT.assign((size_t)g.nx, 0.0);
    for (const auto& mp : ps) {
        int i0;
        double S[3];
        const int ns = shape_1d(mp.p.x.x, g.x0, g.dx, g.nx, shape, i0, S);
        size_t c[3];
        double w[3];
        for (int a = 0; a < ns; ++a) {
            c[a] = (size_t)((i0 + a) % g.nx);
            w[a] = mp.w * S[a];
        }
        for (int k = 0; k < ns; ++k) {
            const Vec3 u{vx[c[k]], vy[c[k]], vz[c[k]]};
            kT[c[k]] += w[k] * mp.p.m * norm2(mp.p.v - u);
            wsum[c[k]] += w[k];
        }
    }
    for (size_t k = 0; k < kT.size(); ++k)
        if (wsum[k] > 0) kT[k] /= 3.0 * wsum[k];
}

}  // namespace pic
