# The code behind notebooks/stability.ipynb: one function per section, each
# returning a table of checks (nbtools.compare): value from the code, value
# predicted by the theory, difference and tolerance. Cases from
# tests/cases/icn.yaml (tolerances as in tests/numerics/test_icn.py), runs from runs/.

import matplotlib.pyplot as plt
import numpy as np

from config import load_cases, load_run, run_config
from measure import energy_change
from nb_pic import RUNS
from nbtools import compare
from stability import compressional_G, k_mode, measure_G, whistler_G_icn, whistler_omega

NX, DX = 64, 1e-4          # the grid of the PIC tests: 64 cells of 0.1 mm
DENSITIES = (1e21, 1e22, 1e23, 1e24, 1e25)     # m^-3, the density scans


def whistler():
    # Ions held fixed, B0 along k: |G| of the code vs the ICN theory
    # |1 + a + a^2/2 + a^3/4|, a = i w dt (cases of icn.yaml, 1% of 1 - |G|).
    # Figure: |G| vs w dt, theory of ICN and of an explicit step (E from the
    # old B, not in the code), code at more steps (n = 1e23, m = 16).
    rows = []
    for name, c in load_cases("icn.yaml", "whistler").items():
        theory = whistler_G_icn(c["n0"], 1.0, k_mode(c["m"], NX, DX), DX, c["dt"])
        code = measure_G("whistler", c["n0"], c["m"], c["dt"])
        rows.append((f"{name}: 1 - |G| (damping per step)", 1 - code, 1 - theory, 0.01))

    wdt = np.linspace(0, 2.6, 300)
    a = 1j * wdt
    fig = plt.figure(figsize=(6, 3.8))
    plt.plot(wdt, np.sqrt(1 + wdt**2), "C3--", label=r"explicit step (theory): $\sqrt{1 + (\omega\Delta t)^2}$")
    plt.plot(wdt, np.abs(1 + a + a**2 / 2 + a**3 / 4), "C0-", label=r"ICN (theory): $|1 + a + a^2/2 + a^3/4|$, $a = i\omega\Delta t$")
    k = k_mode(16, NX, DX)
    for dt in (4e-11, 7e-11, 1e-10, 1.3e-10, 1.6e-10):
        plt.plot(whistler_omega(1e23, 1.0, k, DX) * dt, measure_G("whistler", 1e23, 16, dt), "o", color="C0", mec="k", ms=5)
    plt.axhline(1, color="k", lw=0.8)
    plt.plot([], [], "o", color="C0", mec="k", ms=5, label="ICN code (one mode seeded)")
    plt.gca().set(title="Whistler: amplification per step", xlabel=r"$\omega\,\Delta t$", ylabel=r"$|G|$", ylim=(0.5, 1.6))
    plt.legend(fontsize=7, loc="upper left")
    return compare(numerics=rows), fig


def compressional():
    # B0 across k, fastest mode (m = 16) at dt = 1e-10 s, n = 1e21 .. 1e25,
    # 20000 steps: no growth, |G| - 1 < 1e-5 (an explicit step, theory: in the label).
    rows = []
    for n0 in DENSITIES:
        explicit = compressional_G(n0, 1.0, k_mode(16, NX, DX), DX, 1e-10) - 1
        rows.append((f"n = {n0:.0e}: |G| - 1 (explicit step: {explicit:.2g})",
                     measure_G("compressional", n0, 16, 1e-10, steps=20000) - 1, "< 1e-5", None))
    return compare(numerics=rows), None


def run_energy(n0, dt=1e-10):
    # runs/uniform_1d.yaml at density n0 (and another dt, same duration):
    # largest |E / E0 - 1| of the total energy
    cfg = load_run(RUNS / "uniform_1d.yaml")
    cfg["plasma"][0]["n"] = n0
    cfg["time"] = dict(dt=dt, steps=int(round(2e-7 / dt)), stride=100)
    diag, _ = run_config(cfg)
    return energy_change(diag)


def runs():
    # runs/uniform_1d.yaml at n = 1e21 .. 1e25: energy within 10% at n >= 1e24,
    # noise heating (> 10%) below; the same with dt / 4 (within 10%): what is
    # left does not come from the time step.
    # Figure: energy change vs n, with dt and dt / 4.
    rows, e1, e4 = [], [], []
    for n0 in DENSITIES:
        e1.append(run_energy(n0))
        e4.append(run_energy(n0, dt=2.5e-11))
        rows += [(f"n = {n0:.0e}: energy change", e1[-1], "< 0.1" if n0 >= 1e24 else "> 0.1", None),
                 (f"n = {n0:.0e}: energy change with dt/4 / with dt", e4[-1] / e1[-1], 1.0, 0.1)]
    fig = plt.figure(figsize=(6, 3.8))
    plt.loglog(DENSITIES, e1, "o-", label=r"$\Delta t = 10^{-10}$ s")
    plt.loglog(DENSITIES, e4, "s--", label=r"$\Delta t / 4$")
    plt.axhline(0.1, color="k", ls=":", lw=1)
    plt.gca().set(title="runs/uniform_1d.yaml: total energy over 2000 steps", xlabel=r"n (m$^{-3}$)", ylabel=r"largest $|E/E_0 - 1|$")
    plt.legend(fontsize=7)
    return compare(numerics=rows), fig
