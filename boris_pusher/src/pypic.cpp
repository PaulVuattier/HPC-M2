// pypic: Python bindings (pybind11) for the Boris pusher and the hybrid PIC
// code, so the tests can drive the C++ directly from a notebook.
//
// Particles cross the boundary as numpy arrays, one particle per row:
//   Boris : (N, 8)  q, m, x, y, z, vx, vy, vz
//   PIC   : (N, 9)  q, m, x, y, z, vx, vy, vz, w
// Grid fields are (3, nx), component first;
// component c of E/B sits at its own Yee offset (offset_x_1d, ...).
//
// Build: cmake -S . -B build -DPython_EXECUTABLE=$(which python3)
//        cmake --build build        -> build/pypic.cpython-*.so

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "ampere.hpp"
#include "diagnostics.hpp"
#include "faraday.hpp"
#include "field.hpp"
#include "gridlayout.hpp"
#include "loader.hpp"
#include "moments.hpp"
#include "ohm.hpp"
#include "pic_step.hpp"
#include "pusher.hpp"
#include "utils.hpp"

namespace py = pybind11;
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using V3 = std::array<double, 3>;

namespace {

Vec3 vec(const V3& a) { return {a[0], a[1], a[2]}; }

// --- particles <-> numpy ----------------------------------------------------

void check_rows(const Arr& a, py::ssize_t cols) {
    if (a.ndim() != 2 || a.shape(1) != cols)
        throw std::invalid_argument("particles must be an (N, " +
                                    std::to_string(cols) + ") array");
}

std::vector<Particle> to_particles(const Arr& a) {
    check_rows(a, 8);
    auto r = a.unchecked<2>();
    std::vector<Particle> ps((size_t)a.shape(0));
    for (py::ssize_t k = 0; k < a.shape(0); ++k) {
        Particle& p = ps[(size_t)k];
        p.q = r(k, 0);
        p.m = r(k, 1);
        p.x = {r(k, 2), r(k, 3), r(k, 4)};
        p.v = {r(k, 5), r(k, 6), r(k, 7)};
    }
    return ps;
}

std::vector<pic::MacroParticle> to_macro(const Arr& a) {
    check_rows(a, 9);
    auto r = a.unchecked<2>();
    std::vector<pic::MacroParticle> ps((size_t)a.shape(0));
    for (py::ssize_t k = 0; k < a.shape(0); ++k) {
        pic::MacroParticle& mp = ps[(size_t)k];
        mp.p.q = r(k, 0);
        mp.p.m = r(k, 1);
        mp.p.x = {r(k, 2), r(k, 3), r(k, 4)};
        mp.p.v = {r(k, 5), r(k, 6), r(k, 7)};
        mp.w = r(k, 8);
    }
    return ps;
}

Arr from_macro(const std::vector<pic::MacroParticle>& ps) {
    Arr a({(py::ssize_t)ps.size(), (py::ssize_t)9});
    auto r = a.mutable_unchecked<2>();
    for (py::ssize_t k = 0; k < (py::ssize_t)ps.size(); ++k) {
        const Particle& p = ps[(size_t)k].p;
        const double row[9] = {p.q,   p.m,   p.x.x, p.x.y,           p.x.z,
                               p.v.x, p.v.y, p.v.z, ps[(size_t)k].w};
        for (int c = 0; c < 9; ++c) r(k, c) = row[c];
    }
    return a;
}

// --- grid arrays <-> numpy --------------------------------------------------

// One flat grid array (n, vx, ...) as a numpy array of shape (nx,).
Arr scalar(const pic::Grid1D& g, const std::vector<double>& f) {
    Arr a(g.nx);
    std::copy(f.begin(), f.end(), a.mutable_data());
    return a;
}

// Three flat component arrays as one (3, nx) numpy array.
Arr stack3(const pic::Grid1D& g, const std::vector<double>* f) {
    Arr a({(py::ssize_t)3, (py::ssize_t)g.nx});
    double* out = a.mutable_data();
    for (int c = 0; c < 3; ++c)
        out = std::copy(f[c].begin(), f[c].end(), out);
    return a;
}

// Fill three flat component arrays from a (3, nx) numpy array.
void unstack3(const pic::Grid1D& g, const Arr& a, std::vector<double>* f) {
    const size_t n = (size_t)g.nx;
    if ((size_t)a.size() != 3 * n || a.shape(0) != 3)
        throw std::invalid_argument("field must have shape (3, grid shape)");
    const double* in = a.data();
    for (int c = 0; c < 3; ++c) f[c].assign(in + c * n, in + (c + 1) * n);
}

std::vector<double> flat(const Arr& a, size_t n, const char* name) {
    if ((size_t)a.size() != n)
        throw std::invalid_argument(std::string(name) +
                                    " must have the grid shape");
    return std::vector<double>(a.data(), a.data() + n);
}

// E, B, n and bulk velocity at every grid point.
void grid_coords(const pic::Grid1D& g, py::dict& d) {
    Arr i(g.nx), x(g.nx);
    for (int k = 0; k < g.nx; ++k) {
        i.mutable_data()[k] = k;
        x.mutable_data()[k] = g.x0 + k * g.dx;
    }
    d["i"] = i;
    d["x"] = x;
}
py::dict grid_table(const pic::Grid1D& g, const std::vector<double>& n,
                    const std::vector<double>& vx,
                    const std::vector<double>& vy,
                    const std::vector<double>& vz) {
    py::dict d;
    grid_coords(g, d);
    const char* comp = "xyz";
    for (int c = 0; c < 3; ++c)
        d[py::str(std::string("E") + comp[c])] = scalar(g, g.E[c]);
    for (int c = 0; c < 3; ++c)
        d[py::str(std::string("B") + comp[c])] = scalar(g, g.B[c]);
    d["n"] = scalar(g, n);
    d["vx"] = scalar(g, vx);
    d["vy"] = scalar(g, vy);
    d["vz"] = scalar(g, vz);
    return d;
}

// --- full hybrid PIC run ----------------------------------------------------

// deposit options from their names: shape cic|tsc, weight number|charge,
// smooth = number of 1-2-1 passes
pic::DepositOpts make_deposit(const std::string& shape, const std::string& weight, int smooth) {
    pic::DepositOpts d;
    if (shape != "cic" && shape != "tsc") throw std::invalid_argument("shape must be cic|tsc");
    if (weight != "number" && weight != "charge")
        throw std::invalid_argument("weight must be number|charge");
    if (smooth < 0) throw std::invalid_argument("smooth must be >= 0");
    d.shape = shape == "tsc" ? 2 : 1;
    d.charge = weight == "charge";
    d.smooth = smooth;
    return d;
}

pic::PicOpts make_opts(double kTe, const std::string& freeze, const pic::DepositOpts& dep) {
    pic::PicOpts o;
    o.kTe = kTe;
    o.dep = dep;
    o.freeze_E = (freeze == "E" || freeze == "EB");
    o.freeze_B = (freeze == "B" || freeze == "EB");
    if (freeze != "none" && !o.freeze_E && !o.freeze_B)
        throw std::invalid_argument("freeze must be none|E|B|EB");
    return o;
}

// Particles + grid + moments, advanced with the 3-step iterated
// Crank-Nicolson icn_step. At construction the moments of t = 0 are
// deposited and E^0 is computed from Ohm's law (pic_step.hpp init_fields).
struct Hybrid {
    pic::Grid1D g;
    std::vector<pic::MacroParticle> ps;
    double dt;
    pic::PicOpts opt;
    std::vector<double> n, vx, vy, vz;
    long nstep = 0;

    Hybrid(const pic::Grid1D& g_, const Arr& parts, double dt_, double kTe,
           const std::string& freeze, const std::string& shape,
           const std::string& weight, int smooth)
        : g(g_), ps(to_macro(parts)), dt(dt_),
          opt(make_opts(kTe, freeze, make_deposit(shape, weight, smooth))) {
        if (!(dt > 0)) throw std::invalid_argument("need dt > 0");
        pic::init_fields(ps, g, opt, n, vx, vy, vz);
    }

    double time() const { return nstep * dt; }

    void step(int k) {
        for (int s = 0; s < k; ++s) {
            pic::icn_step(ps, g, dt, opt, n, vx, vy, vz);
            ++nstep;
        }
    }

    std::array<double, 10> diag() const {
        return pic::diag_row(ps, g, n, g.dx, 0.0, time());  // div B = 0 in 1D
    }

    // Advance `steps` steps; diagnostics now, every `stride` steps and at
    // the last step.
    py::dict run(int steps, int stride) {
        if (steps < 0 || stride < 1)
            throw std::invalid_argument("need steps >= 0, stride >= 1");
        std::vector<std::array<double, 10>> rows{diag()};
        for (int s = 1; s <= steps; ++s) {
            step(1);
            if (s % stride == 0 || s == steps) rows.push_back(diag());
        }
        const char* keys[10] = {"t",       "K",        "WdB", "Ndep", "Wsum",
                                "Bz_mean", "max_divB", "Px",  "Py",   "Pz"};
        py::dict d;
        for (int c = 0; c < 10; ++c) {
            Arr col((py::ssize_t)rows.size());
            for (size_t r = 0; r < rows.size(); ++r)
                col.mutable_data()[r] = rows[r][(size_t)c];
            d[keys[c]] = col;
        }
        return d;
    }
};

void bind_hybrid(py::module_& m) {
    using H = Hybrid;
    using G = pic::Grid1D;
    py::class_<H>(m, "Hybrid1D")
        .def(py::init<const G&, const Arr&, double, double, const std::string&,
                      const std::string&, const std::string&, int>(),
             py::arg("grid"), py::arg("particles"), py::arg("dt"),
             py::arg("kTe") = 0.0, py::arg("freeze") = "none",
             py::arg("shape") = "cic",
             py::arg("weight") = "number", py::arg("smooth") = 0)
        .def("step", &H::step, py::arg("n") = 1, "advance n PIC steps")
        .def("run", &H::run, py::arg("steps"), py::arg("stride") = 1,
             "advance `steps` steps; return the diagnostics (dict of arrays)")
        .def_property_readonly("grid", [](H& h) -> G& { return h.g; },
                               py::return_value_policy::reference_internal)
        .def_property_readonly("particles", [](const H& h) { return from_macro(h.ps); })
        .def("grid_table", [](const H& h) {
            return grid_table(h.g, h.n, h.vx, h.vy, h.vz);
        }, "E, B, n and bulk velocity at every grid point");
}

// Grid fields and set_uniform.
void bind_grid_common(py::class_<pic::Grid1D>& c) {
    using G = pic::Grid1D;
    c.def_readonly("nx", &G::nx)
        .def_readonly("dx", &G::dx)
        .def_readonly("x0", &G::x0)
        .def_property("E", [](const G& g) { return stack3(g, g.E); },
                      [](G& g, const Arr& a) { unstack3(g, a, g.E); })
        .def_property("B", [](const G& g) { return stack3(g, g.B); },
                      [](G& g, const Arr& a) { unstack3(g, a, g.B); })
        .def("set_uniform", [](G& g, const V3& e, const V3& b) {
            g.set_uniform(vec(e), vec(b));
        }, py::arg("E"), py::arg("B"));
}

}  // namespace

PYBIND11_MODULE(pypic, m) {
    m.doc() = "Boris pusher and hybrid PIC code (C++) for the notebooks";

    m.attr("Q_PROTON") = Q_PROTON;
    m.attr("M_PROTON") = M_PROTON;
    m.attr("MU0") = pic::MU0;
    m.attr("ELEM") = pic::ELEM;

    // --- Boris pusher in uniform fields ---
    m.def("run_boris", [](const Arr& parts, const V3& E, const V3& B,
                          double dt, int steps, int stride) {
        if (steps < 0 || stride < 1 || dt <= 0)
            throw std::invalid_argument("need steps >= 0, stride >= 1, dt > 0");
        std::vector<Particle> ps = to_particles(parts);
        const py::ssize_t N = (py::ssize_t)ps.size();
        std::vector<double> t;
        std::vector<Particle> snaps;  // snapshot-major: (nsnap, N)
        auto snap = [&](double time) {
            t.push_back(time);
            snaps.insert(snaps.end(), ps.begin(), ps.end());
        };
        snap(0.0);
        for (int s = 1; s <= steps; ++s) {
            boris_push_array(ps, vec(E), vec(B), dt);
            if (s % stride == 0 || s == steps) snap(s * dt);
        }
        const py::ssize_t S = (py::ssize_t)t.size();
        py::dict d;
        Arr ta(S);
        std::copy(t.begin(), t.end(), ta.mutable_data());
        d["t"] = ta;
        const char* keys[6] = {"x", "y", "z", "vx", "vy", "vz"};
        for (int c = 0; c < 6; ++c) {
            Arr col({S, N});
            double* o = col.mutable_data();
            for (size_t k = 0; k < snaps.size(); ++k) {
                const Particle& p = snaps[k];
                const double v[6] = {p.x.x, p.x.y, p.x.z, p.v.x, p.v.y, p.v.z};
                o[k] = v[c];
            }
            d[keys[c]] = col;
        }
        return d;
    }, py::arg("particles"), py::arg("E"), py::arg("B"), py::arg("dt"),
       py::arg("steps"), py::arg("stride") = 1,
       "push with boris_push_array; return t (nsnap,) and x..vz (nsnap, N), "
       "saved at step 0, every stride steps and at the last step");

    // --- grid layout ---
    m.def("offset_x_1d", &pic::offset_x_1d, py::arg("is_e"), py::arg("comp"));

    // --- grids ---
    py::class_<pic::Grid1D> g1(m, "Grid1D");
    g1.def(py::init<int, double, double>(), py::arg("nx"), py::arg("dx"),
           py::arg("x0") = 0.0)
        .def("set_sine_ez", &pic::Grid1D::set_sine_ez, py::arg("a"), py::arg("k"))
        .def("set_sine_ex", &pic::Grid1D::set_sine_ex, py::arg("a"), py::arg("k"));
    bind_grid_common(g1);

    // --- field solvers, moments, gather ---
    m.def("faraday", [](pic::Grid1D& g, double dt) { pic::faraday(g, dt); },
          py::arg("grid"), py::arg("dt"));

    m.def("ampere", [](const pic::Grid1D& g) {
        std::vector<double> j[3] = {std::vector<double>((size_t)g.nx),
                                    std::vector<double>((size_t)g.nx),
                                    std::vector<double>((size_t)g.nx)};
        pic::ampere(g, j[0].data(), j[1].data(), j[2].data());
        return stack3(g, j);
    }, py::arg("grid"), "current j = curl B / mu0 at the nodes, shape (3, nx)");


    auto order = [](const std::string& shape) { return make_deposit(shape, "number", 0).shape; };
    m.def("gather", [order](const pic::Grid1D& g, double x, const std::string& shape) {
        Vec3 E, B;
        pic::gather_1d(g, x, E, B, order(shape));
        return py::make_tuple(V3{E.x, E.y, E.z}, V3{B.x, B.y, B.z});
    }, py::arg("grid"), py::arg("x"), py::arg("shape") = "cic", "(E, B) interpolated at x");

    m.def("deposit", [](const pic::Grid1D& g, const Arr& parts, const std::string& shape,
                        const std::string& weight, int smooth) {
        const std::vector<pic::MacroParticle> ps = to_macro(parts);
        const pic::DepositOpts o = make_deposit(shape, weight, smooth);
        std::vector<double> n, v[3], kT;
        pic::deposit_1d(ps, g, n, v[0], v[1], v[2], o);
        pic::deposit_temperature_1d(ps, g, v[0], v[1], v[2], kT, o.shape);
        return py::make_tuple(scalar(g, n), stack3(g, v), scalar(g, kT));
    }, py::arg("grid"), py::arg("particles"), py::arg("shape") = "cic",
       py::arg("weight") = "number", py::arg("smooth") = 0,
       "(n, v, kT) at the nodes: density, bulk velocity (3, nx), temperature (J); "
       "shape cic|tsc, weight number|charge, smooth = 1-2-1 passes");

    // --- particle loading from moment profiles ---
    m.def("load", [](const pic::Grid1D& g, const Arr& n, const Arr& v, const Arr& kT,
                     int ppc, double q, double m, unsigned seed, bool quiet) {
        const size_t N = (size_t)g.nx;
        std::vector<double> vc[3];
        unstack3(g, v, vc);
        const std::vector<double> nc = flat(n, N, "n"), tc = flat(kT, N, "kT");
        return from_macro(pic::load_1d(g, ppc, q, m, nc.data(), vc[0].data(), vc[1].data(),
                                       vc[2].data(), tc.data(), seed, quiet));
    }, py::arg("grid"), py::arg("n"), py::arg("v"), py::arg("kT"), py::arg("ppc"),
       py::arg("q") = Q_PROTON, py::arg("m") = M_PROTON, py::arg("seed") = 0,
       py::arg("quiet") = false,
       "macro-particles (N, 9) from per-cell profiles n (nx,), v (3, nx) and kT "
       "(nx,), J: ppc per cell, Maxwellian velocities");

    // --- full PIC loop ---
    bind_hybrid(m);
}
