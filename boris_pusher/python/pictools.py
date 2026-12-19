# Helpers shared by the notebooks and the tests: particle arrays, Boris and
# PIC runs (1D), and one field-solver step on sine fields, all through pypic.
#
# pypic is looked for on sys.path, then in $PYPIC_BUILD, then in build/.

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import pypic
except ImportError:
    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, os.environ.get("PYPIC_BUILD", str(ROOT / "build")))
    import pypic

Q, M = pypic.Q_PROTON, pypic.M_PROTON            # proton charge (C), mass (kg)


def plasma(n0, ppc=20, vth=1e4, nx=64, dx=1e-4, quiet=False, profile=None, vbulk=None, seed=0):
    # Macro-particles (rows q, m, x, y, z, vx, vy, vz, w) for a plasma of density n0.
    #   quiet: evenly spaced particles; profile(x): density shape; vbulk(x): bulk velocity
    rng = np.random.default_rng(seed)
    N = nx * ppc
    x = (np.arange(N) + 0.5) * dx / ppc if quiet else rng.uniform(0, nx * dx, N)
    w = n0 * dx / ppc * (profile(x) if profile else np.ones(N))
    v = rng.normal(0, vth, (N, 3)) if vth else np.zeros((N, 3))
    if vbulk:
        v += np.column_stack(vbulk(x))
    return np.column_stack([np.full(N, Q), np.full(N, M), x, np.zeros(N), np.zeros(N), v, w])


def push(particles, E=(0, 0, 0), B=(0, 0, 1), steps=1000, stride=1, dt=1e-10):
    # Boris pusher in uniform E, B. particles: rows q, m, x, y, z, vx, vy, vz.
    # Returns t (nsnap,) and x, y, z, vx, vy, vz (nsnap, N): column p = particle p;
    # for a single particle the columns are dropped: (nsnap,).
    particles = np.atleast_2d(particles)
    d = pypic.run_boris(particles, E, B, dt, steps, stride)
    if len(particles) == 1:
        d = {k: v[:, 0] if v.ndim == 2 else v for k, v in d.items()}
    return d


def run_pic(particles, nx=64, dx=1e-4, dt=1e-10, steps=1000, stride=10,
            te=0.0, field="uniform", E=(0, 0, 0), B=(0, 0, 1), freeze="none"):
    # Run the PIC loop in C++. Returns (diag, grid), dicts of numpy arrays:
    #   diag: at t = 0, every `stride` steps and at the end -> t, K (ion kinetic energy),
    #         WdB (magnetic perturbation energy), Ndep (deposited particle number),
    #         Wsum (sum of weights), Bz_mean, max_divB (0 in 1D), Px, Py, Pz
    #   grid: final E, B, n, v on the grid, shape (nx,)
    #   te: electron temperature kTe (J); freeze: none|E|B|EB keeps those fields fixed
    #   time step: 3-step iterated Crank-Nicolson (pic_step.hpp icn_step)
    #   field="sine": Ez = 1e3 sin(kx) V/m over one box length, Ex = Ey = 0, B as given
    #   E at t = 0 comes from Ohm's law unless E is frozen (so E and field matter with freeze E|EB)
    g = pypic.Grid1D(nx, dx)
    g.set_uniform(E, B)
    if field == "sine":
        g.set_sine_ez(1e3, 2 * np.pi / (nx * dx))
    sim = pypic.Hybrid1D(g, particles, dt, kTe=te, freeze=freeze)
    diag = sim.run(steps, stride)
    return diag, sim.grid_table()


def yee_position(is_e, c, i, h):
    # x where component c (0, 1, 2 = x, y, z) of E (is_e) or B is stored, for
    # grid index i and cell size h
    return (i + pypic.offset_x_1d(is_e, c)) * h


def unit(op, nx=32):
    # One field operator ("ampere" or "faraday") on analytic sine fields, in a periodic box of
    # length 1 with nx cells (k = 2 pi). Each component is set at its own Yee position, the
    # operator is applied once, and each result is compared at the place where it is stored:
    #   ampere : mu0 j = curl B (current at the nodes)
    #   faraday: B_new = B_old - dt curl E, dt = 1e-3, B_old = (0, 2, -1)
    # Returns a table: comp, i, x, num (code), exact, one row per component and grid point.
    K, DT, h = 2 * np.pi, 1e-3, 1.0 / nx
    sin, cos = np.sin, np.cos
    i = np.arange(nx)
    at = lambda is_e, c: yee_position(is_e, c, i, h)
    g = pypic.Grid1D(nx, h)
    rows = []

    def add(comp, x, num, exact):
        rows.append(pd.DataFrame({"comp": comp, "i": i, "x": x, "num": num, "exact": exact}))

    if op == "ampere":
        # By = cos kx, Bz = sin kx
        B = np.zeros((3, nx))
        B[1] = cos(K * at(False, 1))
        B[2] = sin(K * at(False, 2))
        g.B = B
        J = pypic.ampere(g) * pypic.MU0
        x = i * h                                        # the current lives at the nodes
        add("jy", x, J[1], -K * cos(K * x))
        add("jz", x, J[2], -K * sin(K * x))
    else:
        # Ey = cos kx, Ez = sin kx
        E = np.zeros((3, nx))
        b0 = (0.0, 2.0, -1.0)
        E[1] = cos(K * at(True, 1))
        E[2] = sin(K * at(True, 2))
        g.E = E
        g.B = np.array(b0)[:, None] * np.ones((3, nx))
        pypic.faraday(g, DT)
        Bn = g.B
        x = at(False, 1)
        add("By", x, Bn[1], b0[1] + DT * K * cos(K * x))
        x = at(False, 2)
        add("Bz", x, Bn[2], b0[2] + DT * K * sin(K * x))
    return pd.concat(rows, ignore_index=True)
