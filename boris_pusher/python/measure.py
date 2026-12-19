# Measurements on the C++ code, shared by the tests (tests/, which assert on
# them) and the notebooks (python/nb_*.py, which tabulate and plot them).
# Each function runs the code for one case and returns plain numbers.

from pathlib import Path

import numpy as np

from config import EV, SPECIES, build, load_run
from pictools import M, plasma, pypic, run_pic, unit, yee_position

RUNS = Path(__file__).resolve().parent.parent / "runs"


# --- Boris pusher --------------------------------------------------------------

def basis(b):
    # two unit vectors e1, e2 with (e1, e2, b) right-handed
    e1 = np.cross(b, [1.0, 0, 0] if abs(b[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(b, e1)


def vectors(d, keys):
    # (nsnap, N, 3) array from three columns of run_boris
    return np.stack([d[k] for k in keys], axis=-1)


def gyration(species, B, wdt, v0=1e5, orbits=20):
    # One particle in B only, velocity v0 perpendicular to B, for `orbits`
    # gyrations with omega_c dt = wdt. Returns the measured rotation rate of v
    # about B (signed: < 0 for q > 0), the exact and Boris frequencies, the mean
    # radius and r_L, the largest | |v|/v0 - 1 |, and the positions (for plots).
    q, m = SPECIES[species]
    B = np.array(B, dtype=float)
    Bm = np.linalg.norm(B)
    b = B / Bm
    w = abs(q) * Bm / m
    dt = wdt / w
    e1, e2 = basis(b)
    d = pypic.run_boris(np.array([[q, m, 0, 0, 0, *(v0 * e1)]]), (0, 0, 0), tuple(B), dt,
                        int(round(orbits * 2 * np.pi / wdt)))
    X, V = vectors(d, ("x", "y", "z"))[:, 0], vectors(d, ("vx", "vy", "vz"))[:, 0]
    rel = X - X.mean(axis=0)
    return {"q": q,
            "turn": np.polyfit(d["t"], np.unwrap(np.arctan2(V @ e2, V @ e1)), 1)[0],
            "omega_c": w,
            "omega_boris": (2 / dt) * np.arctan(wdt / 2),
            "radius": np.linalg.norm(rel - np.outer(rel @ b, b), axis=1),
            "r_L": m * v0 / (abs(q) * Bm),
            "speed_error": np.abs(np.linalg.norm(V, axis=1) / v0 - 1).max(),
            "x": X}


def drift(species, E, B, n=20, orbits=40, wdt=0.05):
    # n particles with random velocities in crossed E, B (E made perpendicular
    # to B), `orbits` Boris orbits. The guiding centre x + (m / (q B^2)) v x B
    # drifts; it still oscillates a little during an orbit, so its drift is
    # measured between its averages over the first and the last orbit.
    # Returns the theory E x B / B^2, the drift of each particle
    # (perpendicular to B), the largest change of the speed in the drift frame
    # | |v - E x B / B^2| / its start - 1 | (exactly kept by Boris), and t,
    # positions and guiding centres (for plots).
    q, m = SPECIES[species]
    B = np.array(B, dtype=float)
    Bm = np.linalg.norm(B)
    b = B / Bm
    E = np.array(E, dtype=float) - (np.array(E) @ b) * b
    rng = np.random.default_rng(0)
    P = np.array([[q, m, 0, 0, 0, *rng.normal(0, 2e4, 3)] for _ in range(n)])
    per = np.pi / np.arctan(wdt / 2)                  # steps per Boris orbit
    d = pypic.run_boris(P, tuple(E), tuple(B), wdt * m / (abs(q) * Bm), int(round(orbits * per)), 1)
    X, V = vectors(d, ("x", "y", "z")), vectors(d, ("vx", "vy", "vz"))
    gc = X + (m / (q * Bm**2)) * np.cross(V, B)
    k = int(round(per))
    vd = (gc[-k:].mean(axis=0) - gc[:k].mean(axis=0)) / (d["t"][-k:].mean() - d["t"][:k].mean())
    vE = np.cross(E, B) / Bm**2
    speed = np.linalg.norm(V - vE, axis=2)
    return {"theory": vE, "drift": vd - np.outer(vd @ b, b), "speed_error": np.abs(speed / speed[0] - 1).max(),
            "t": d["t"], "x": X, "gc": gc}


def acceleration(species, E=(1e3, -2e2, 5e2), steps=1000, dt=1e-12):
    # E only: largest relative difference of v from v0 + (q/m) E t
    q, m = SPECIES[species]
    E, v0 = np.array(E, dtype=float), np.array([1e4, 0, -3e3])
    d = pypic.run_boris(np.array([[q, m, 0, 0, 0, *v0]]), tuple(E), (0, 0, 0), dt, steps, steps)
    v = np.array([d[k][-1, 0] for k in ("vx", "vy", "vz")])
    exact = v0 + (q / m) * E * steps * dt
    return np.abs(v - exact).max() / np.abs(exact).max()


# --- field solvers and gather ---------------------------------------------------

def solver_errors(op, nx):
    # largest error of each component of one Ampere / Faraday step (unit()),
    # relative to its amplitude (for Faraday: to the change of B)
    d = unit(op, nx)
    errors = {}
    for comp in sorted(set(d["comp"])):
        s = d["comp"] == comp
        base = d["exact"][s].mean() if op == "faraday" else 0.0
        errors[comp] = np.abs(d["num"][s] - d["exact"][s]).max() / np.abs(d["exact"][s] - base).max()
    return errors


def gather_error(is_e, c, nx, points=200):
    # sin(2 pi x) in component c of E (is_e) or B, set where that component is
    # stored (box of length 1); largest gather error at random points
    h = 1.0 / nx
    g = pypic.Grid1D(nx, h)
    x = yee_position(is_e, c, np.arange(nx), h)
    field = np.zeros((3, nx))
    field[c] = np.sin(2 * np.pi * x)
    if is_e:
        g.E = field
    else:
        g.B = field
    error = 0.0
    for px, _ in np.random.default_rng(0).uniform(0, 1, (points, 2)):     # (same random points as before)
        E, B = pypic.gather(g, px)
        error = max(error, abs((E if is_e else B)[c] - np.sin(2 * np.pi * px)))
    return error


# --- particle loading -----------------------------------------------------------

DX = 1e-4
N0, V0, T0 = 1e24, 1e4, 10 * EV                 # m^-3, m/s, J


class Loading:
    # Profiles of density, flow and temperature over one box period, and the
    # grid they are loaded on (nx cells of DX):
    #   n = N0 (1 + 1/2 sin kx), v_x = V0 cos kx, kT = T0 (1 + 1/2 cos kx)
    # centres / nodes: x of the cell centres / grid nodes.

    def __init__(self, nx):
        self.nx = nx
        self.k = 2 * np.pi / (nx * DX)
        self.grid = pypic.Grid1D(nx, DX)
        self.centres, self.nodes = (np.arange(nx) + 0.5) * DX, np.arange(nx) * DX

    def n(self, x):
        return N0 * (1 + 0.5 * np.sin(self.k * x))

    def vx(self, x):
        return V0 * np.cos(self.k * x)

    def kT(self, x):
        return T0 * (1 + 0.5 * np.cos(self.k * x))

    def load(self, ppc, seed=0, quiet=False):
        # macro-particles (N, 9) from the profiles at the cell centres
        v = np.zeros((3, self.nx))
        v[0] = self.vx(self.centres)
        return pypic.load(self.grid, self.n(self.centres), v, self.kT(self.centres), ppc=ppc, seed=seed, quiet=quiet)

    def noise(self, ppc, seed=0):
        # deposit a random load: spread of n, v_x and kT around the profiles
        # (v_x in units of v_th), measured and expected (CIC: each node sees
        # 2 cells, so sqrt(2 (1/3 - 1/4) / ppc), 1 / sqrt(1.5 ppc),
        # sqrt(2 / (3 x 1.5 ppc)))
        n, u, kT = pypic.deposit(self.grid, self.load(ppc, seed))
        f = 1.5
        measured = {"n": np.std(n / self.n(self.nodes) - 1),
                    "v": np.std(u[0] - self.vx(self.nodes)) / np.sqrt(T0 / M),
                    "T": np.std(kT / self.kT(self.nodes) - 1)}
        expected = {"n": np.sqrt(2 * (1 / 3 - 1 / 4) / ppc),
                    "v": 1 / np.sqrt(f * ppc),
                    "T": np.sqrt(2 / (3 * f * ppc))}
        return measured, expected

    def maxwellian_spread(self, ppc, seed=0):
        # spread of v - v(cell) over sqrt(kT/m) in each cell and component, averaged
        p = self.load(ppc, seed)
        cell = np.floor(p[:, 2] / DX).astype(int)
        xc = self.centres
        dv = p[:, 5:8] - np.column_stack([self.vx(xc)[cell], 0 * cell, 0 * cell])
        vth = np.sqrt(self.kT(xc) / M)
        return np.mean([np.std(dv[cell == c], axis=0) / vth[c] for c in range(len(xc))])


# --- deposit of known distributions --------------------------------------------

SHAPES_1D = ["Gaussian", "sine", "two Gaussians", "large discontinuity"]


def shape(name, x, L):
    # density (relative to N0) and bulk v_x (m/s) of a named profile over a
    # periodic box of length L, at the cell centres x
    k = 2 * np.pi / L
    zero = 0 * x
    w = 0.05 * L                                        # width of a Gaussian
    bump = lambda cx: np.exp(-0.5 * (x - cx)**2 / w**2)
    if name == "Gaussian":                              # one bump on a 0.2 background
        return 0.2 + bump(L / 2), zero
    if name == "sine":
        return 1 + 0.5 * np.sin(k * x), zero
    if name == "two Gaussians":                         # at L/4 and 3L/4, no background:
        return bump(L / 4) + bump(3 * L / 4), zero      # ~4e-6 of the peak between them
    if name == "large discontinuity":                   # n x20 and u_x from +V0 to -V0 between two cells
        left = x < L / 2
        return np.where(left, 0.1, 2.0), np.where(left, V0, -V0)
    raise ValueError(name)


def quiet_deposit(name, nx=64, ppc=16):
    # Quiet start (evenly spaced, symmetric in each cell), cold, from a named
    # profile given at the cell centres. CIC is then exact: every node gets
    # half of the weight of each adjacent cell, so
    #   n(node) = mean of n over the adjacent cells
    #   u(node) = n-weighted mean of u over them
    #   kT(node) = m sum_c n_c (u_c - u)^2 / (3 sum_c n_c)   (a velocity jump
    #              between cells looks like a temperature)
    # Returns the code and these predictions at the nodes, and the cell values.
    L = nx * DX
    g = pypic.Grid1D(nx, DX)
    xc = (np.arange(nx) + 0.5) * DX
    rel, ux = shape(name, xc, L)
    v = np.zeros((3, nx))
    v[0] = ux
    p = pypic.load(g, N0 * rel, v, np.zeros(nx), ppc=ppc, quiet=True)
    p = p[p[:, 8] > 0]                                  # vacuum: no particles at all
    n, u, kT = pypic.deposit(g, p)
    nc = N0 * rel
    # cells around node i: i-1, i
    around = lambda a: [a, np.roll(a, 1)]
    ns, us = around(nc), around(ux)
    n_th = sum(ns) / len(ns)
    total = sum(ns)
    empty = total == 0                                  # no particle reaches the node: u = kT = 0
    safe = np.where(empty, 1.0, total)
    u_th = np.where(empty, 0.0, sum(a * b for a, b in zip(ns, us)) / safe)
    kT_th = np.where(empty, 0.0, M * sum(a * (b - u_th)**2 for a, b in zip(ns, us)) / (3 * safe))
    return {"n": n, "u": u[0], "kT": kT, "n_th": n_th, "u_th": u_th, "kT_th": kT_th,
            "x": np.arange(nx) * DX, "xc": xc, "n_cell": nc, "u_cell": ux, "particles": len(p)}


def shape_errors(d):
    # errors of a quiet_deposit() against its predictions: n relative where
    # particles reach the node, u / V0, kT / T0, and the largest |n|, |u|, kT
    # at the nodes no particle reaches (must be exactly 0)
    occupied = d["n_th"] > 0
    vac = ~occupied
    return {"n": np.abs(d["n"][occupied] / d["n_th"][occupied] - 1).max(),
            "u": np.abs(d["u"] - d["u_th"]).max() / V0,
            "kT": np.abs(d["kT"] - d["kT_th"]).max() / T0,
            "vacuum": max(np.abs(d["n"][vac]).max(), np.abs(d["u"][vac]).max(), np.abs(d["kT"][vac]).max()) if vac.any() else 0.0,
            "vacuum nodes": int(vac.sum())}


def random_deposit(name, ppc, nx=64, seed=0):
    # 1D, random positions (pypic.load), cold, a named profile per cell. On
    # average a node gets half of each adjacent cell, as in the quiet start:
    #   <n> = (n_left + n_right) / 2
    # and each particle adds its weight times a CIC fraction uniform on [0, 1]
    # (variance 1/12), so the noise at a node is exactly
    #   sigma^2 = (n_left^2 + n_right^2) / (12 ppc)
    # (relative: sqrt(1 / (6 ppc)) for a uniform n). Returns n, <n>, sigma at
    # the nodes, the cell values, and the rms of (n - <n>) / sigma (1 expected).
    g = pypic.Grid1D(nx, DX)
    xc = (np.arange(nx) + 0.5) * DX
    rel, ux = shape(name, xc, nx * DX)
    p = pypic.load(g, N0 * rel, np.zeros((3, nx)), np.zeros(nx), ppc=ppc, seed=seed)
    n, _, _ = pypic.deposit(g, p)
    nl, nr = np.roll(N0 * rel, 1), N0 * rel                # cells left and right of node i
    mean = (nl + nr) / 2
    sigma = np.sqrt((nl**2 + nr**2) / (12 * ppc))
    return {"n": n, "mean": mean, "sigma": sigma, "x": np.arange(nx) * DX, "xc": xc, "n_cell": N0 * rel,
            "rms": np.sqrt(np.mean(((n - mean) / sigma)**2))}


LOAD_CASES = ["Gaussian n, uniform T", "sine n, v and T", "two Gaussians, counter-moving",
              "discontinuity in n, v and T"]


def load_profiles(case, x, L):
    # n / N0, v_x (m/s), kT (J) per cell for the loader tests (section 6),
    # built on the profiles of section 3
    k = 2 * np.pi / L
    left = x < L / 2
    if case == "Gaussian n, uniform T":
        return shape("Gaussian", x, L)[0], 0 * x, np.full_like(x, T0)
    if case == "sine n, v and T":
        return shape("sine", x, L)[0], V0 * np.cos(k * x), T0 * (1 + 0.5 * np.cos(k * x))
    if case == "two Gaussians, counter-moving":                # left bump at +V0, right bump at -V0
        return shape("two Gaussians", x, L)[0], np.where(left, V0, -V0), np.full_like(x, T0)
    if case == "discontinuity in n, v and T":                  # n x20, v +V0 -> -V0, kT 4 kT0 -> kT0
        n, v = shape("large discontinuity", x, L)
        return n, v, np.where(left, 4 * T0, T0)
    raise ValueError(case)


def loader_deposit(case, ppc, nx=64, seed=0):
    # pypic.load (random positions, Maxwellian velocities) from the profiles of
    # a case, then deposit. Expected values at node i, from its two cells
    # l = i-1, r = i (each node gets on average half of each cell):
    #   <n>  = (n_l + n_r) / 2                   sigma_n^2 = (n_l^2 + n_r^2) / (12 ppc)
    #   <u>  = (n_l u_l + n_r u_r) / (n_l + n_r)  sigma_u^2 = (kT / m) / N
    #   <kT> = [(n_l T_l + n_r T_r) + m n_l n_r (u_l - u_r)^2 / (3 (n_l + n_r))] / (n_l + n_r) x (1 - 1/N)
    #                                             sigma_kT = <kT> sqrt(2 / (3 N))
    # with N = 3 ppc (n_l + n_r)^2 / (4 (n_l^2 + n_r^2)) the effective number
    # of particles of the node (CIC weights; 1.5 ppc for a uniform n). (1 - 1/N):
    # the spread is measured around the measured u. Returns the deposit,
    # expected values, s.d. and the rms of (code - expected) / s.d. per moment.
    g = pypic.Grid1D(nx, DX)
    xc = (np.arange(nx) + 0.5) * DX
    n_c, u_c, T_c = load_profiles(case, xc, nx * DX)
    v = np.zeros((3, nx))
    v[0] = u_c
    p = pypic.load(g, N0 * n_c, v, T_c, ppc=ppc, seed=seed)
    n, u, kT = pypic.deposit(g, p)
    nl, nr = np.roll(n_c, 1), n_c
    ul, ur = np.roll(u_c, 1), u_c
    Tl, Tr = np.roll(T_c, 1), T_c
    s = nl + nr
    Neff = 3 * ppc * s**2 / (4 * (nl**2 + nr**2))
    exp = {"n": N0 * s / 2,
           "u": (nl * ul + nr * ur) / s,
           "kT": ((nl * Tl + nr * Tr) + M * nl * nr * (ul - ur)**2 / (3 * s)) / s * (1 - 1 / Neff)}
    sd = {"n": N0 * np.sqrt((nl**2 + nr**2) / (12 * ppc)),
          "u": np.sqrt(exp["kT"] / M / Neff),
          "kT": exp["kT"] * np.sqrt(2 / (3 * Neff))}
    code = {"n": n, "u": u[0], "kT": kT}
    rms = {m_: np.sqrt(np.mean(((code[m_] - exp[m_]) / sd[m_])**2)) for m_ in code}
    return {"code": code, "expected": exp, "sd": sd, "rms": rms, "x": np.arange(nx) * DX, "xc": xc,
            "cells": {"n": N0 * n_c, "u": u_c, "kT": T_c}}


DISTRIBUTIONS = ["drifting Maxwellian", "two beams"]   # one Gaussian, two Gaussians at two velocities


def velocities(kind, N, rng):
    # (N, 3) velocities of a named distribution, and its predicted bulk
    # velocity u and temperature kT = m <|v - u|^2> / 3 (vth = sqrt(T0/m))
    vth = np.sqrt(T0 / M)
    gauss = rng.normal(0, 1, (N, 3)) * vth
    every = lambda k: np.arange(N) % k == 0             # an exact fraction 1/k of the particles
    if kind == "drifting Maxwellian":                  # shifted by V0 along x
        return gauss + [V0, 0, 0], [V0, 0, 0], T0
    if kind == "two beams":                            # +-3 vth along x, alternately: equal densities
        sign = np.where(every(2), 1.0, -1.0)
        return gauss + np.outer(sign, [3 * vth, 0, 0]), [0, 0, 0], T0 + M * (3 * vth)**2 / 3
    raise ValueError(kind)


class _Mixture:
    # equal-or-weighted mixture of frozen scipy distributions (cdf, pdf)
    def __init__(self, parts):
        self.parts = parts                              # [(weight, dist)]

    def cdf(self, v):
        return sum(w * d.cdf(v) for w, d in self.parts)

    def pdf(self, v):
        return sum(w * d.pdf(v) for w, d in self.parts)


def marginals(kind):
    # the exact distribution of each velocity component (3 frozen scipy
    # distributions with cdf and pdf)
    from scipy.stats import norm
    vth = np.sqrt(T0 / M)
    R = 3 * vth
    if kind == "drifting Maxwellian":
        return [norm(V0, vth), norm(0, vth), norm(0, vth)]
    if kind == "two beams":
        return [_Mixture([(0.5, norm(R, vth)), (0.5, norm(-R, vth))]), norm(0, vth), norm(0, vth)]
    return None


def marginal_cdf(kind, comp):
    # exact cumulative distribution of velocity component comp
    return marginals(kind)[comp].cdf


def marginal_pdf(kind, comp, v):
    # exact probability density of velocity component comp at v
    return marginals(kind)[comp].pdf(v)


def ks_pvalues(kind, v):
    # Kolmogorov-Smirnov test of each velocity component of the particles
    # against the exact marginal of the distribution: p-values (3,)
    from scipy.stats import kstest
    return np.array([kstest(v[:, c], marginal_cdf(kind, c)).pvalue for c in range(3)])


def distribution_moments(kind, nx=64, ppc=2000, seed=0):
    # uniform density, random positions, velocities of a named distribution:
    # deposited bulk velocity and temperature (mean over the nodes) vs the
    # prediction. Returns u (3,), kT, the predictions, and the velocities.
    rng = np.random.default_rng(seed)
    g = pypic.Grid1D(nx, DX)
    p = pypic.load(g, np.full(nx, N0), np.zeros((3, nx)), np.zeros(nx), ppc=ppc, seed=seed)
    v, u_th, kT_th = velocities(kind, len(p), rng)
    p[:, 5:8] = v
    n, u, kT = pypic.deposit(g, p)
    return {"u": u.mean(axis=1), "kT": kT.mean(), "u_th": np.array(u_th, dtype=float), "kT_th": kT_th, "v": v,
            "n_error": np.abs(n / N0 - 1).max(), "ks": ks_pvalues(kind, v)}


# --- density: conservation -----------------------------------------

def conservation(kind, steps=500):
    # Coupled run (fields evolve) of a plasma of a named kind; largest
    # |sum n dV / sum w - 1| over the outputs (periodic box: must be 0).
    #   thermal 1D        uniform, v_th = 1e4 m/s
    #   drifting sine 1D  n0 (1 + 1/2 sin kx), bulk 2e4 m/s: the profile crosses the boundary
    #   hot 1D            v_th = 1e6 m/s: particles cross ~1 cell per step
    L = 64 * DX
    k = 2 * np.pi / L
    if kind == "thermal 1D":
        diag, _ = run_pic(plasma(N0, ppc=40, seed=4), steps=steps, stride=50)
    elif kind == "drifting sine 1D":
        p = plasma(N0, ppc=40, seed=4, profile=lambda x: 1 + 0.5 * np.sin(k * x),
                   vbulk=lambda x: (np.full_like(x, 2e4), 0 * x, 0 * x))
        diag, _ = run_pic(p, steps=steps, stride=50)
    elif kind == "hot 1D":
        diag, _ = run_pic(plasma(N0, ppc=40, vth=1e6, seed=4), steps=steps, stride=50, dt=1e-11)
    else:
        raise ValueError(kind)
    return np.abs(diag["Ndep"] / diag["Wsum"] - 1).max()


# --- energy: runs with various fields --------------------------------------------

def energy_run(n0, B, dt=None, wave=None, freeze="none", T=None):
    # runs/uniform_1d.yaml at density n0 with
    # uniform B (T), optionally another time step (same duration T),
    # frozen fields, and a wave set in B at t = 0: wave = [component, amplitude
    # (T)], a sine of one wavelength in the box at the component's Yee position.
    # Returns the diagnostics (t, K, WdB, ...).
    cfg = load_run(RUNS / "uniform_1d.yaml")
    cfg["plasma"][0]["n"] = n0
    cfg["fields"] = {"B": list(B)}
    cfg["freeze"] = freeze
    t = cfg["time"]
    T = T or t["dt"] * t["steps"]
    dt = dt or t["dt"]
    steps = int(round(T / dt))
    cfg["time"] = dict(dt=dt, steps=steps, stride=max(1, steps // 100))
    sim = build(cfg)
    if wave is not None:
        c, a = wave
        g = sim.grid
        Bg = g.B
        nx = Bg.shape[-1]
        x = (np.arange(nx) + (0.0 if c == 0 else 0.5)) * DX         # Bx at the nodes, By, Bz half a cell right
        Bg[c] += a * np.sin(2 * np.pi * x / (nx * DX))
        g.B = Bg
        sim = pypic.Hybrid1D(g, sim.particles, dt, freeze=freeze)
    return sim.run(steps, cfg["time"]["stride"])


def energy_change(diag):
    # largest |E / E0 - 1| of the total energy K + W_dB (inf if the run blew up)
    e = diag["K"] + diag["WdB"]
    return np.abs(e / e[0] - 1).max() if np.all(np.isfinite(e)) else np.inf


# --- coupled runs of unusual plasmas ----------------------------------------------

def unusual_run(dist=None, name=None, n0=1e24, B=(0, 0, 1.0), dt=None, T=None):
    # Coupled run (fields evolve) of a plasma with velocities of a named
    # distribution (uniform n) or a named shape (Maxwellian at kT0, vacuum
    # cells empty): 64 cells, 20 per cell, dt = 1e-10 s, T = 2e-7 s.
    # Returns the diagnostics.
    nx = 64
    dt = dt or 1e-10
    T = T or 2e-7
    g = pypic.Grid1D(nx, DX)
    xc = (np.arange(nx) + 0.5) * DX
    rel, ux = shape(name, xc, nx * DX) if name else (np.ones_like(xc), 0 * xc)
    v = np.zeros((3, nx))
    v[0] = ux
    p = pypic.load(g, n0 * rel, v, np.full(nx, 0.0 if dist else T0), ppc=20, seed=6)
    p = p[p[:, 8] > 0]
    if dist:
        p[:, 5:8], _, _ = velocities(dist, len(p), np.random.default_rng(1))
    g.set_uniform((0, 0, 0), tuple(B))
    sim = pypic.Hybrid1D(g, p, dt)
    steps = int(round(T / dt))
    return sim.run(steps, max(1, steps // 100))
