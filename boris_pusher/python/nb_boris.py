# The code behind notebooks/boris_tests.ipynb: one function per test, each
# returning a table of checks (nbtools.compare): value from the code, value
# predicted by the theory, difference and tolerance. Test cases from
# tests/cases/boris.yaml; tolerances as in tests/*/test_boris.py.

import matplotlib.pyplot as plt
import numpy as np

import measure
from config import SPECIES, load_cases
from nbtools import compare
from pictools import M, Q, push

B0, DT = 1.0, 1e-10                # 1 T; 1e-10 s, about 650 steps per proton gyration
WC = Q * B0 / M                    # proton cyclotron frequency
TC = 2 * np.pi / WC                # proton cyclotron period


def power(x, y):
    # fitted power p of y ~ x^p (log-log least squares)
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def is_scan(c, key, other, value):
    # a case of the E or B scan: `other` field equal to `value`, `key` along one axis
    return list(c[other]) == value and sum(x != 0 for x in c[key]) == 1


def gyration():
    # every gyration case of boris.yaml: one particle in B only, 20 orbits
    # (|v| constant: see energy()). B scan (proton, 0.01 to 10 T, same w dt):
    # radius ~ 1/B and frequency ~ B, fitted powers to rounding.
    # Figure: one orbit of three cases in the plane perpendicular to B (in
    # units of r_L, arrow = direction of rotation); radius and frequency vs B.
    physics, numerics, scan = [], [], []
    cases = load_cases("boris.yaml", "gyration")
    gs = {name: measure.gyration(c["species"], c["B"], c["wdt"]) for name, c in cases.items()}
    for name, c in cases.items():
        g = gs[name]
        worst = g["radius"][np.argmax(np.abs(g["radius"] / g["r_L"] - 1))]
        numerics.append((f"{name}: frequency / Boris (2/dt) atan(w dt/2)", abs(g["turn"]) / g["omega_boris"], 1.0, 1e-12))
        physics += [(f"{name}: frequency / w_c, tol (w dt)^2", abs(g["turn"]) / g["omega_c"], 1.0, c["wdt"]**2),
                    (f"{name}: radius / r_L (worst point), tol (w dt)^2", worst / g["r_L"], 1.0, c["wdt"]**2),
                    (f"{name}: turns opposite to q (1 = yes)", float(np.sign(g["turn"]) == -np.sign(g["q"])), 1.0, 0.0)]
        if c["species"] == "proton" and c["B"][:2] == [0, 0]:
            scan.append((c["B"][2], g["radius"].mean(), abs(g["turn"])))
    B, r, w = (np.array([x[i] for x in scan]) for i in range(3))
    physics += [("B scan (0.01 to 10 T): power of B in the radius", power(B, r), -1.0, 1e-9),
                ("B scan (0.01 to 10 T): power of B in the frequency", power(B, w), 1.0, 1e-9)]

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for name, col, lw, ls in [("proton, B = 1 T", "C0", 4, "-"), ("oxygen ion, tilted B", "C1", 2, "-"),
                              ("electron, weak B, large step", "C3", 1.2, "--")]:
        c, g = cases[name], gs[name]
        e1, e2 = measure.basis(np.array(c["B"]) / np.linalg.norm(c["B"]))
        rel = (g["x"] - g["x"].mean(axis=0)) / g["r_L"]
        n = int(round(2 * np.pi / c["wdt"])) + 1                  # one orbit
        a, b = rel[:n] @ e1, rel[:n] @ e2
        ax[0].plot(a, b, color=col, lw=lw, ls=ls, alpha=0.8, label=f"{name} (q {'< 0' if g['q'] < 0 else '> 0'})")
        k = n // 8
        ax[0].annotate("", xy=(a[k + 2], b[k + 2]), xytext=(a[k], b[k]),
                       arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5, mutation_scale=15))
    ax[0].set(title="one orbit, plane perpendicular to B\n(all on the circle of radius r_L)", xlabel=r"$e_1 / r_L$", ylabel=r"$e_2 / r_L$ (B out of the page)")
    ax[0].set_aspect("equal"); ax[0].legend(fontsize=7, loc="lower left")
    Bs = np.logspace(-2.2, 1.2, 50)
    ax[1].loglog(Bs, M * 1e5 / (Q * Bs), "k-", lw=1, label=r"$r_L = m v_0 / (|q| B)$")
    ax[1].loglog(B, r, "o", color="C0", label="code (mean radius)")
    ax[1].set(title="proton: radius vs B", xlabel="B (T)", ylabel="radius (m)")
    ax[2].loglog(Bs, Q * Bs / M, "k-", lw=1, label=r"$\omega_c = |q| B / m$")
    ax[2].loglog(B, w, "o", color="C0", label="code (rotation rate of v)")
    ax[2].set(title="proton: frequency vs B", xlabel="B (T)", ylabel="frequency (rad/s)")
    for a in ax[1:]:
        a.legend(fontsize=7)
    fig.tight_layout()
    return compare(physics=physics, numerics=numerics), fig


def gyration_order():
    # proton in B along z, 20 orbits, w dt from 3e-3 to 0.3: error of the
    # frequency and of the mean radius vs the exact motion. Boris theory:
    #   frequency (2/dt) atan(w dt/2)  -> error 1 - (2/(w dt)) atan(w dt/2) ~ (w dt)^2/12
    #   radius    r_L sqrt(1 + (w dt/2)^2) -> error ~ (w dt)^2/8
    wdt = np.logspace(-2.5, -0.5, 7)
    gs = [measure.gyration("proton", [0, 0, 1.0], x) for x in wdt]
    f_code = np.array([abs(abs(g["turn"]) / g["omega_c"] - 1) for g in gs])
    r_code = np.array([g["radius"].mean() / g["r_L"] - 1 for g in gs])
    f_theory = 1 - (2 / wdt) * np.arctan(wdt / 2)
    r_theory = np.sqrt(1 + wdt**2 / 4) - 1
    slope = lambda e: np.polyfit(np.log(wdt), np.log(e), 1)[0]
    worst = lambda code, theory: np.abs(code / theory - 1).max()      # over the 7 values of w dt
    rows = [("frequency error: largest |code / (1 - (2/(w dt)) atan(w dt/2)) - 1|", worst(f_code, f_theory), 0.0, 1e-6),
            ("mean radius error: largest |code / (sqrt(1 + (w dt/2)^2) - 1) - 1|", worst(r_code, r_theory), 0.0, 0.01),
            ("order of the frequency error in w dt", slope(f_code), 2.0, 0.025),
            ("order of the radius error in w dt", slope(r_code), 2.0, 0.025)]
    fig = plt.figure(figsize=(5.5, 3.6))
    plt.loglog(wdt, f_code, "o", color="C0", label="frequency, code")
    plt.loglog(wdt, f_theory, "-", color="C0", lw=1, label=r"$1 - \frac{2}{\omega\Delta t}\arctan\frac{\omega\Delta t}{2}$")
    plt.loglog(wdt, r_code, "s", color="C1", label="mean radius, code")
    plt.loglog(wdt, r_theory, "-", color="C1", lw=1, label=r"$\sqrt{1 + (\omega\Delta t/2)^2} - 1$")
    plt.gca().set(title="Gyration: relative error vs the exact motion", xlabel=r"$\omega_c\,\Delta t$", ylabel="relative error")
    plt.legend(fontsize=7)
    return compare(numerics=rows), fig


def energy():
    # B only: a proton for 1000 orbits at B = 0.01 to 10 T (w dt = 0.01):
    # kinetic energy constant. E x B: in the drift frame the motion is a pure
    # gyration, |v - E x B / B^2| constant, E = 1e2 to 1e5 V/m (B = 1 T,
    # w dt = 0.05, 1000 orbits). Figure: both relative changes over the orbits.
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for B, col in zip([0.01, 0.1, 1.0, 10.0], ["C0", "C1", "C2", "C3"]):
        wc = Q * B / M
        dt = 0.01 / wc
        d = push([Q, M, 0, 0, 0, 1e5, 0, 3e4], B=(0, 0, B), dt=dt, steps=int(1000 * 2 * np.pi / 0.01), stride=500)
        K = 0.5 * M * (d["vx"]**2 + d["vy"]**2 + d["vz"]**2)
        change = np.abs(K / K[0] - 1)
        rows.append((f"B only, B = {B:g} T, 1000 orbits: largest |K / K0 - 1|", change.max(), 0.0, 1e-12))
        nz = change > 0                                          # exact zeros: not on a log axis
        ax[0].semilogy(d["t"][nz] * wc / (2 * np.pi), change[nz], ".", ms=[6, 4, 2, 2][int(np.log10(B)) + 2], color=col,
                       label=f"B = {B:g} T")
    for E, col in zip([1e2, 1e3, 1e4, 1e5], ["C0", "C1", "C2", "C3"]):
        wc = Q / M
        dt = 0.05 / wc
        d = push([Q, M, 0, 0, 0, 2e4, 1e4, 3e3], E=(0, E, 0), dt=dt, steps=int(1000 * 2 * np.pi / 0.05), stride=50)
        s = np.hypot(np.hypot(d["vx"] - E, d["vy"]), d["vz"])        # E x B / B^2 = (E, 0, 0) for B = 1 T along z
        change = np.abs(s / s[0] - 1)
        rows.append((f"E x B, E = {E:.0e} V/m, 1000 orbits: largest | |v - vE| / start - 1 |", change.max(), 0.0, 1e-12))
        nz = change > 0
        ax[1].semilogy(d["t"][nz] * wc / (2 * np.pi), change[nz], ".", ms=2, color=col, label=f"E = {E:.0e} V/m")
    ax[0].set(title=r"B only: $|K/K_0 - 1|$ (proton, $\omega_c\Delta t$ = 0.01;" "\n" r"0.01, 0.1, 1 T: the same run in units of $1/\omega_c$)",
              xlabel="orbits", ylabel="relative change", ylim=(1e-16, 1e-12))
    ax[1].set(title=r"E$\times$B: $|\,|v - v_E|/|v - v_E|_0 - 1|$ (B = 1 T)" "\n" r"$v_E = \mathbf{E}\times\mathbf{B}/B^2$",
              xlabel="orbits", ylim=(1e-16, 1e-12))
    for a in ax:
        a.axhline(2.2e-16, color="k", ls=":", lw=1)                 # double precision
        a.legend(fontsize=7, markerscale=4, loc="upper left", ncol=2)
    fig.tight_layout()
    return compare(physics=rows), fig


def drift():
    # E only (every electric_only case, |E| = 1e2 to 1e5 V/m): v = v0 + (q/m) E t;
    # then every drift case of boris.yaml: 20 particles with random
    # velocities, 40 orbits, guiding-centre drift vs E x B / B^2; E scan
    # (B = 1 T) and B scan (E = 1e3 V/m): power of E and of B in the drift.
    # Figure: three orbits of 5 protons in crossed fields with their guiding
    # centres; drift speed vs E/B for every case.
    rows = [(f"E only, {name}: largest |v - (v0 + q E t / m)| / |v|", measure.acceleration(c["species"], c["E"]), 0.0, 1e-12)
            for name, c in load_cases("boris.yaml", "electric_only").items()]
    cases = load_cases("boris.yaml", "drift")
    ds = {name: measure.drift(c["species"], c["E"], c["B"]) for name, c in cases.items()}
    for name, d in ds.items():
        theory = np.linalg.norm(d["theory"])
        rows.append((f"{name}: worst particle |v_drift - E x B / B^2| / |E x B / B^2|",
                     np.linalg.norm(d["drift"] - d["theory"], axis=1).max() / theory, 0.0, 1e-5))
    speed = lambda name: np.linalg.norm(ds[name]["drift"], axis=1).mean()
    escan = [n for n, c in cases.items() if c["species"] == "proton" and is_scan(c, "E", "B", [0, 0, 1.0])]
    bscan = [n for n, c in cases.items() if c["species"] == "proton" and is_scan(c, "B", "E", [0, 1e3, 0])]
    E = np.array([cases[n]["E"][1] for n in escan])
    B = np.array([cases[n]["B"][2] for n in bscan])
    rows += [("E scan (1e2 to 1e5 V/m, B = 1 T): power of E in the drift speed", power(E, [speed(n) for n in escan]), 1.0, 1e-5),
             ("B scan (0.01 to 10 T, E = 1e3 V/m): power of B in the drift speed", power(B, [speed(n) for n in bscan]), -1.0, 1e-5)]

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    d = ds["proton, E = 1e4, B = 1"]
    n = int(round(3 * np.pi / np.arctan(0.05 / 2)))                # three orbits
    for p in range(5):
        ax[0].plot(d["x"][:n, p, 0] * 1e3, d["x"][:n, p, 1] * 1e3, color=f"C{p}", lw=1)
        ax[0].plot(d["gc"][:n, p, 0] * 1e3, d["gc"][:n, p, 1] * 1e3, color=f"C{p}", lw=2.5, alpha=0.5)
    ax[0].set(title="5 protons, E = 1e4 V/m along y, B = 1 T along z\n(thin: orbit, thick: guiding centre)",
              xlabel="x (mm)", ylabel="y (mm)")
    ax[0].set_aspect("equal")
    for names, mk, ms, lab in [(escan, "o", 11, "E scan (B = 1 T)"), (bscan, "s", 6, "B scan (E = 1e3 V/m)"),
                               ([n for n in cases if n not in escan + bscan], "^", 7, "tilted fields, electron")]:
        th = [np.linalg.norm(ds[n]["theory"]) for n in names]
        ax[1].loglog(th, [speed(n) for n in names], mk, ms=ms, mfc="none", mew=1.5, label=f"code, {lab}")
    x = np.logspace(1.5, 5.5, 10)
    ax[1].loglog(x, x, "k-", lw=1, label=r"$|\mathbf{E}\times\mathbf{B}|/B^2$")
    ax[1].set(title="drift speed (mean of 20 particles)", xlabel=r"$|\mathbf{E}\times\mathbf{B}|/B^2$ (m/s)", ylabel="code (m/s)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    return compare(physics=rows), fig


def species():
    # 50 protons, 50 alphas, 50 oxygen ions in one array, with a larger step
    # (10 oxygen orbits): gyration frequency (B only) vs the Boris frequency
    # (2/dt) atan(w dt/2) of each species, and drift (E x B) vs E/B; one
    # particle of each species from the same velocity: radius ratio m/q to
    # the proton (2 and 16) within (w dt)^2.
    # Figure: those three orbits; guiding-centre x of the 150 ions vs t.
    names = ["proton", "alpha", "oxygen ion"]
    rng = np.random.default_rng(3)
    ions = np.array([[*SPECIES[s], *rng.uniform(-1e-3, 1e-3, 2), 0, *rng.normal(0, 2e4, 3)]
                     for s in names for _ in range(50)])
    dt, steps = 4e-10, int(10 * 16 * TC / 4e-10)
    gyr = push(ions, steps=steps, stride=20, dt=dt)
    dri = push(ions, E=(0, 1e4, 0), steps=steps, stride=20, dt=dt)
    omega = -np.polyfit(gyr["t"], np.unwrap(np.arctan2(gyr["vy"], gyr["vx"]), axis=0), 1)[0]
    gcx = dri["x"] + dri["vy"] / (ions[:, 0] / ions[:, 1] * B0)
    vd = np.polyfit(dri["t"], gcx, 1)[0]
    numerics = []
    for k, s in enumerate(names):
        q, m = SPECIES[s]
        ids = slice(50 * k, 50 * (k + 1))
        w = q * B0 / m
        numerics.append((f"{s}: gyration frequency (worst of 50) vs Boris", omega[ids][np.argmax(np.abs(omega[ids] - w))],
                         (2 / dt) * np.arctan(w * dt / 2), 1e-12, "rad/s"))
    physics = [("all species: drift speed (worst of 150) vs E/B", vd[np.argmax(np.abs(vd - 1e4 / B0))], 1e4 / B0, 1e-4, "m/s")]
    one = np.array([[*SPECIES[s], 0, 0, 0, 1e5, 0, 0] for s in names])
    orb = push(one, steps=int(16 * TC / dt) + 1, stride=1, dt=dt)
    radius = [np.hypot(orb["x"][:, k] - orb["x"][:, k].mean(), orb["y"][:, k] - orb["y"][:, k].mean()).mean() for k in range(3)]
    wdt = Q * B0 / M * dt
    physics += [("radius alpha / proton (same velocity)", radius[1] / radius[0], 2.0, wdt**2),
                ("radius oxygen ion / proton (same velocity)", radius[2] / radius[0], 16.0, wdt**2)]

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, s in enumerate(names):
        ax[0].plot(orb["x"][:, k] * 1e3, orb["y"][:, k] * 1e3, color=f"C{k}", label=f"{s} (m/q = {[1, 2, 16][k]} m_p/e)")
        ax[1].plot(dri["t"] * 1e6, (gcx[:, 50 * k:50 * (k + 1)] - gcx[0, 50 * k:50 * (k + 1)]) * 1e3, color=f"C{k}", lw=0.6, alpha=0.6)
        ax[1].plot([], [], color=f"C{k}", label=f"{s} (50)")
    ax[0].plot(0, 0, "ko", ms=4)
    ax[0].set(title="B only, same start and velocity (one array)", xlabel="x (mm)", ylabel="y (mm)",
              xlim=(-3.5, 3.5), ylim=(-4.8, 0.8))
    ax[0].set_aspect("equal"); ax[0].legend(fontsize=7, loc="lower left")
    ax[1].plot(dri["t"] * 1e6, 1e4 / B0 * dri["t"] * 1e3, "k--", lw=1.5, label="E/B t")
    ax[1].set(title="E = 1e4 V/m, B = 1 T: guiding centre of the 150 ions", xlabel=r"t ($\mu$s)", ylabel=r"$x_{gc} - x_{gc}(0)$ (mm)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    return compare(physics=physics, numerics=numerics), fig
