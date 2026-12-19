# The code behind notebooks/pic_tests.ipynb: one function per test, each
# returning a table of checks (nbtools.compare): value from the code, value
# predicted by the theory, difference and tolerance. Test cases from
# tests/cases/*.yaml, runs from runs/; tolerances as in tests/.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import measure
from config import load_cases
from nbtools import compare
from pictools import plasma, pypic, run_pic
from measure import V0

RUNS = Path(__file__).resolve().parent.parent / "runs"


def solvers():
    # every solver case of fields.yaml: error of one Ampere / Faraday step on
    # sine fields from 8 to 128 cells; order between 32 and 64 cells (must be
    # 2) and error at 64 cells, worst component of each case; gather of a sine
    # in each component of E and B: worst order (> 1.8; a
    # component read half a cell off stays near order 0).
    # Figure: error vs number of cells for every component, slope -2 expected.
    nxs = np.array([8, 16, 32, 64, 128])
    rows = []
    fig = plt.figure(figsize=(6, 4))
    for (name, c), mark in zip(load_cases("fields.yaml", "solver_order").items(), "osd^"):
        errors = [measure.solver_errors(c["op"], nx) for nx in nxs]
        orders, e64 = [], []
        for comp in errors[0]:
            e = np.array([err[comp] for err in errors])
            orders.append(np.log2(e[2] / e[3]))
            e64.append(e[3])
            plt.loglog(nxs, e, mark + "-", lw=0.8, ms=4, label=f"{name} {comp}")
        rows += [(f"{name}: order (32 -> 64 cells), worst component", orders[np.argmax(np.abs(np.array(orders) - 2))], 2.0, 0.025),
                 (f"{name}: relative error at 64 cells, worst component", max(e64), "< 2e-3", None)]
    plt.loglog(nxs, 0.4 * (8 / nxs)**2, "k--", lw=1.5, label=r"$\propto \Delta x^2$")
    plt.gca().set(title="Field solvers: error of one step on a sine", xlabel="cells", ylabel="relative error")
    plt.legend(fontsize=6, ncol=2)
    orders = [np.log2(measure.gather_error(is_e, k, 32) / measure.gather_error(is_e, k, 64))
              for is_e in (True, False) for k in range(3)]
    rows.append(("gather: order (32 -> 64 cells), worst of the 6 components", min(orders), "> 1.8", None))
    return compare(numerics=rows), fig


def divb():
    # In 1D, div B = dBx/dx: Faraday never changes Bx (no y, z derivatives),
    # so div B = 0 holds exactly if the initial Bx is uniform. Coupled run
    # with warm electrons and a tilted B (all components active), 2000 steps:
    # Bx must stay exactly at its initial value while By, Bz evolve.
    B0 = (0.3, 0.2, 1.0)
    diag, grid = run_pic(plasma(1e24, ppc=20, seed=4), steps=2000, stride=500, te=1e-19, B=B0)
    return compare(physics=[("largest |Bx - Bx(0)| after 2000 steps (T)", np.abs(grid["Bx"] - B0[0]).max(), 0.0, 0.0),
                            ("largest |By - By(0)| (evolves: reported)", np.abs(grid["By"] - B0[1]).max(), None, None, "T"),
                            ("largest |Bz - Bz(0)| (evolves: reported)", np.abs(grid["Bz"] - B0[2]).max(), None, None, "T")])


def moments():
    # Two parts. (1) Quiet start, cold, a profile given per cell: 4 shapes
    # (Gaussian, sine, two Gaussians nearly empty between them, a large
    # discontinuity of n x20 and of u_x).
    # CIC is then exact: each node gets half of the weight of
    # each adjacent cell: n = their mean, u = their n-weighted mean, kT =
    # m sum n_c (u_c - u)^2 / (3 sum n_c) (a velocity jump between cells looks
    # like a temperature); a node no particle reaches gets exactly 0. (2)
    # Uniform density, 2000 per cell, 5 velocity distributions: deposited u
    # and kT = m <|v - u|^2> / 3 vs those of the distribution (1%).
    # Figure: every shape, cells (steps) and deposit at the nodes (dots),
    # u where it is not 0.
    rows = []
    shapes = load_cases("moments.yaml", "shapes")
    deps = {name: measure.quiet_deposit(c["shape"]) for name, c in shapes.items()}
    for name, d in deps.items():
        e = measure.shape_errors(d)
        rows.append((f"quiet {name}: largest |n / mean of adjacent cells - 1|", e["n"], 0.0, 1e-12))
        if np.any(d["u_cell"] != 0):
            rows += [(f"quiet {name}: largest |u - n-weighted mean| / V0", e["u"], 0.0, 1e-12),
                     (f"quiet {name}: largest |kT - m sum n (u_c - u)^2 / (3 sum n)| / T0", e["kT"], 0.0, 1e-12)]
        if e["vacuum nodes"]:
            rows.append((f"quiet {name}: {e['vacuum nodes']} nodes in vacuum, largest |n|, |u|, kT there", e["vacuum"], 0.0, 0.0))
    rows.append(("quiet large discontinuity 1D: apparent kT at the jump (the ions are cold)",
                 deps["large discontinuity 1D"]["kT"].max() / measure.EV, None, None, "eV"))
    dists = {}
    for name, c in load_cases("moments.yaml", "distributions").items():
        d = dists[name] = measure.distribution_moments(c["kind"])
        spread = np.sqrt(d["kT_th"] / measure.M)
        rows += [(f"{name}: largest |u - u_dist| / sqrt(kT/m)", np.abs(d["u"] - d["u_th"]).max() / spread, 0.0, 0.01),
                 (f"{name}: kT (mean over nodes) / kT_dist", d["kT"] / d["kT_th"], 1.0, 0.01)]

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    ax = iter(axes.ravel())
    for name in deps:
        d, a = deps[name], next(ax)
        xc, xn = d["xc"] * 1e3, d["x"] * 1e3
        a.step(xc, d["n_cell"] / measure.N0, where="mid", color="C0", lw=1, label="cells")
        nd = d["n"] / measure.N0
        vac = d["n_th"] == 0
        a.plot(xn[~vac], nd[~vac], "o", color="C0", ms=3, label="nodes (deposit)")
        if vac.any():
            a.plot(xn[vac], nd[vac], "x", color="0.5", ms=4, label="nodes in vacuum (0)")
        a.set_ylim(0, 1.15 * d["n_cell"].max() / measure.N0)
        a.set(title=name, xlabel="x (mm)", ylabel=r"$n / n_0$")
        if np.any(d["u_cell"] != 0):
            b = a.twinx()
            b.step(xc, d["u_cell"] / measure.V0, where="mid", color="C1", lw=0.8)
            b.plot(xn, d["u"] / measure.V0, "s", color="C1", ms=2.5)
            b.set_ylabel(r"$u_x / V_0$ (orange)", color="C1")
        a.legend(fontsize=6, loc="upper right")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    return compare(numerics=rows), fig


def distributions():
    # The particles of moments() part 2 (uniform n, 2000 per cell, 1.3e5
    # particles) follow the distribution asked for: Kolmogorov-Smirnov test
    # of each velocity component against its exact marginal (p-value > 1e-3:
    # the largest gap between the measured and exact cumulative distributions
    # is what random sampling gives).
    # Figure: top, histogram of v_x and v_y of the particles on the exact
    # marginals; bottom, the particles in (v_x, v_y) with the exact 1 and 2
    # s.d. contours.
    vth = np.sqrt(measure.T0 / measure.M)
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for k, kind in enumerate(measure.DISTRIBUTIONS):
        d = measure.distribution_moments(kind)
        v = d["v"] / vth
        rows.append((f"{kind}: KS test of v_x, v_y, v_z vs the exact marginals, smallest p-value", d["ks"].min(), "> 1e-3", None))
        a = axes[0, k]                                  # histograms
        grid = np.linspace(-7, 7, 600)
        for c, col, lab in [(0, "C0", "x"), (1, "C1", "y")]:
            a.hist(v[:, c], bins=np.linspace(-7, 7, 141), density=True, histtype="stepfilled", alpha=0.35, color=col,
                   label=f"particles, $v_{lab}$")
            a.plot(grid, measure.marginal_pdf(kind, c, grid * vth) * vth, "-", color=col, lw=1.2, label=f"exact $f(v_{lab})$")
        a.set(title=f"{kind}: kT = {d['kT'] / measure.T0:.3g} kT0\n(dist. {d['kT_th'] / measure.T0:.3g}; KS p = {d['ks'].min():.2f})",
              xlabel=r"$v / \sqrt{kT_0/m}$", xlim=(-7, 7))
        a.legend(fontsize=6, loc="upper left")
        b = axes[1, k]                                  # (v_x, v_y) below
        sub = v[::41]                                   # odd stride: both beams of "two beams" (alternate by index)
        b.plot(sub[:, 0], sub[:, 1], ".", ms=1.5, color="C2", alpha=0.6, zorder=3)
        t = np.linspace(0, 2 * np.pi, 200)
        centres = {"drifting Maxwellian": [(V0, 0)], "two beams": [(3 * vth, 0), (-3 * vth, 0)]}[kind]
        for cx, cy in centres:
            for r, ls in [(1, "-"), (2, "--")]:
                b.plot(cx / vth + r * np.cos(t), cy / vth + r * np.sin(t), "k", ls=ls, lw=1)
        b.set(xlabel=r"$v_x / \sqrt{kT_0/m}$", ylabel=r"$v_y / \sqrt{kT_0/m}$", xlim=(-7, 7), ylim=(-7, 7))
        b.set_aspect("equal")
    axes[1, 0].set_title("particles (1 in 41); lines: exact 1, 2 s.d.", fontsize=9)
    fig.tight_layout()
    return compare(numerics=rows), fig


def particles_per_cell():
    # The chosen distributions sampled with 4, 16, 64, 256 particles per cell
    # (random positions / velocities). Density shapes (1D): the deposit at
    # the nodes is the quiet one, <n> = mean of the two cells, plus noise of
    # exactly sigma^2 = (n_left^2 + n_right^2) / (12 ppc): rms of
    # (n - <n>) / sigma = 1 (256 cells, within 0.15) at every ppc. Velocity
    # distributions: v_x of all the particles (64 cells x ppc) vs the exact
    # f(v_x), KS p-value > 1e-3 at every ppc.
    # Figure: one row per distribution, one column per ppc: the profile
    # (line), <n> +- sigma (band) and the deposit (dots); the histogram of
    # v_x on f(v_x).
    ppcs = [4, 16, 64, 256]
    rows = []
    shapes = measure.SHAPES_1D
    fig, axes = plt.subplots(len(shapes) + len(measure.DISTRIBUTIONS), len(ppcs), figsize=(16, 19))
    xx = np.linspace(0, 64 * measure.DX, 1000)
    for r, name in enumerate(shapes):
        for c, ppc in enumerate(ppcs):
            rows.append((f"{name}, {ppc} per cell: rms of (n - <n>) / sigma (256 cells)",
                         measure.random_deposit(name, ppc, nx=256)["rms"], 1.0, 0.15))
            d = measure.random_deposit(name, ppc)
            a = axes[r, c]
            x = d["x"] * 1e3
            a.plot(xx * 1e3, measure.shape(name, xx, 64 * measure.DX)[0], "k-", lw=1, label="chosen profile")
            a.fill_between(x, (d["mean"] - d["sigma"]) / measure.N0, (d["mean"] + d["sigma"]) / measure.N0, color="C0",
                           alpha=0.25, step=None, label=r"$\langle n\rangle \pm \sigma$ (theory)")
            a.plot(x, d["n"] / measure.N0, "o", color="C0", ms=3, label="deposited, random")
            a.set(title=f"{name}: {ppc} per cell (rms {d['rms']:.2f})", xlabel="x (mm)", ylabel=r"$n / n_0$")
            if c == 0:
                a.legend(fontsize=7, loc="upper left")
    vth = np.sqrt(measure.T0 / measure.M)
    vv = np.linspace(-7, 7, 600)
    for r, kind in enumerate(measure.DISTRIBUTIONS, start=len(shapes)):
        for c, ppc in enumerate(ppcs):
            d = measure.distribution_moments(kind, ppc=ppc, seed=3)
            rows.append((f"{kind}, {ppc} per cell ({64 * ppc} particles): KS p-value of v_x", d["ks"][0], "> 1e-3", None))
            a = axes[r, c]
            nb_bins = int(np.clip(np.sqrt(64 * ppc), 10, 80))
            a.hist(d["v"][:, 0] / vth, bins=np.linspace(-7, 7, nb_bins + 1), density=True, histtype="stepfilled",
                   alpha=0.35, color="C1", label=f"particles ({64 * ppc})")
            a.plot(vv, measure.marginal_pdf(kind, 0, vv * vth) * vth, "k-", lw=1.2, label="chosen $f(v_x)$")
            a.set(title=f"{kind}: {ppc} per cell (KS p = {d['ks'][0]:.2f})", xlabel=r"$v_x / \sqrt{kT_0/m}$", ylabel="density")
            if c == 0:
                a.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    return compare(numerics=rows), fig


def density():
    # Particles are conserved. (1) Coupled runs (thermal, drifting profile,
    # hot plasma): sum n dV = sum w at every output. (2) Cold plasma at rest:
    # exact equilibrium.
    numerics = [(f"{c['kind']}: largest |sum n dV / sum w - 1| over 500 steps", measure.conservation(c["kind"]), 0.0, 1e-12)
                for c in load_cases("pic.yaml", "density").values()]
    _, eq = run_pic(plasma(1e24, ppc=16, vth=0, quiet=True), steps=2000, stride=500)
    physics = [("cold at rest: largest |n / n0 - 1| after 2000 steps", np.abs(eq["n"] / 1e24 - 1).max(), 0.0, 1e-12),
               ("cold at rest: largest |E|", max(np.abs(eq[c]).max() for c in ("Ex", "Ey", "Ez")), 0.0, 0.0, "V/m")]
    return compare(physics=physics, numerics=numerics), None


energy_change = measure.energy_change


def energy():
    # Total energy K + W_dB of runs/uniform_1d.yaml. Physics: fields frozen,
    # ion energy exact; the coupled runs of tests/cases/pic.yaml, within tol.
    # Numerics, reported (known limits): noise heating where the magnetic
    # energy dominates (n = 1e22; 3 T), and near-vacuum (Ohm's law floors n
    # at 2% of the mean: the run blows up).
    # Figure: energy change over time of every coupled run; energy exchange
    # of the Alfven wave.
    d = measure.energy_run(1e24, (0.5, 0.3, 1.0), freeze="EB")
    physics = [("fields frozen, tilted B: largest |K / K0 - 1|", np.abs(d["K"] / d["K"][0] - 1).max(), 0.0, 1e-12)]
    runs, wave = [], None
    for name, c in load_cases("pic.yaml", "energy").items():
        d = measure.energy_run(c["n0"], c["B"], wave=c.get("wave"))
        runs.append((name, d))
        if "wave" in c:
            wave = (name, d)
        physics.append((f"{name}: largest |E / E0 - 1|", energy_change(d), f"< {c['tol']:g}", None))
    numerics = []
    for name, n0, B in [("B = 1 T across k, n = 1e22", 1e22, (0, 0, 1.0)), ("B = 3 T across k, n = 1e24", 1e24, (0, 0, 3.0))]:
        d = measure.energy_run(n0, B)
        runs.append((name, d))
        numerics.append((f"{name}, noise heating: largest |E / E0 - 1|", energy_change(d), None, None))
    numerics.append(("near-vacuum, two Gaussians (inf: blows up): largest |E / E0 - 1|",
                     energy_change(measure.unusual_run(name="two Gaussians")), None, None))

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for name, d in runs:
        e = d["K"] + d["WdB"]
        ax[0].semilogy(d["t"][1:] * 1e9, np.abs(e[1:] / e[0] - 1), label=name)
    ax[0].axhline(0.1, color="k", ls="--", lw=1)
    ax[0].set(title="coupled runs: total energy", xlabel="t (ns)", ylabel=r"$|E/E_0 - 1|$")
    ax[0].legend(fontsize=7)
    name, d = wave
    e = d["K"] + d["WdB"]
    pct = lambda x: 100 * (x - x[0]) / e[0]
    ax[1].plot(d["t"] * 1e9, pct(d["K"]), label=r"ions $\Delta K$")
    ax[1].plot(d["t"] * 1e9, pct(d["WdB"]), label=r"magnetic $\Delta W_{\delta B}$")
    ax[1].plot(d["t"] * 1e9, pct(e), "k", lw=2, label="total")
    ax[1].set(title=f"{name}\n(n = 1e24)", xlabel="t (ns)", ylabel="change (% of initial energy)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    return compare(physics=physics, numerics=numerics), fig


def loading():
    # pypic.load from profiles n(x), v_x(x), kT(x) given per cell, built on
    # the distributions of section 3 (measure.LOAD_CASES: a Gaussian n; sine
    # n, v and T; two Gaussians moving against each other; a discontinuity
    # of n x20, v and T), random positions, Maxwellian velocities, 4 to 256
    # per cell. On average a node gets half of each adjacent cell, so the
    # expected n, u, kT at a node come from its two cells, and the noise
    # around them has a known size (measure.loader_deposit). Check: rms of
    # (code - expected) / s.d. = 1 for n, u, kT, every case and every ppc
    # (256 cells, within 0.2: a wrong profile, a bias or extra noise moves
    # it away from 1). Velocities: Maxwellian in every cell, spread
    # sqrt(kT/m) (1%) and kurtosis 3 (5%).
    # Figure: every case at 64 per cell, n, u_x, kT: cells (steps), expected
    # +- 1 s.d. (band) and deposit (dots).
    ppcs = [4, 16, 64, 256]
    rows = []
    for case in measure.LOAD_CASES:
        rms = [measure.loader_deposit(case, ppc, nx=256)["rms"] for ppc in ppcs]
        for moment, label in [("n", "n"), ("u", "u_x"), ("kT", "kT")]:
            values = np.array([r[moment] for r in rms])
            worst = values[np.argmax(np.abs(values - 1))]
            rows.append((f"{case}: {label}, rms of (code - expected) / s.d., worst of ppc = 4 .. 256", worst, 1.0, 0.2))
    L = measure.Loading(256)
    rows.append(("velocity spread / sqrt(kT/m), mean over cells (400 per cell)", L.maxwellian_spread(400, seed=1), 1.0, 0.01))
    p = L.load(400, seed=1)
    xc = L.centres
    cell = np.floor(p[:, 2] / measure.DX).astype(int)
    z = (p[:, 5] - L.vx(xc)[cell]) / np.sqrt(L.kT(xc)[cell] / measure.M)
    rows.append(("kurtosis of (v_x - v(cell)) / sqrt(kT/m)", np.mean(z**4) / np.mean(z**2)**2, 3.0, 0.05))
    fig = loading_figure([measure.loader_deposit(case, 64) for case in measure.LOAD_CASES],
                         [f"{case}, 64 per cell" for case in measure.LOAD_CASES])
    return compare(numerics=rows), fig


def loading_figure(deps, titles):
    # rows: one loader_deposit each; columns: n, u_x, kT (cells, expected +- s.d., deposit)
    fig, axes = plt.subplots(len(deps), 3, figsize=(15, 3.1 * len(deps)), squeeze=False)
    vth = np.sqrt(measure.T0 / measure.M)
    units = {"n": (measure.N0, r"$n / n_0$"), "u": (vth, r"$u_x / \sqrt{kT_0/m}$"), "kT": (measure.T0, r"$kT / kT_0$")}
    for row, d, title in zip(axes, deps, titles):
        x, xc = d["x"] * 1e3, d["xc"] * 1e3
        for a, (moment, col) in zip(row, [("n", "C0"), ("u", "C1"), ("kT", "C2")]):
            scale, lab = units[moment]
            e, sd = d["expected"][moment] / scale, d["sd"][moment] / scale
            a.step(xc, d["cells"][moment] / scale, where="mid", color="k", lw=0.8, label="given per cell")
            a.fill_between(x, e - sd, e + sd, color=col, alpha=0.25, label="expected $\\pm$ 1 s.d.")
            a.plot(x, d["code"][moment] / scale, "o", color=col, ms=3, label=f"deposited (rms {d['rms'][moment]:.2f})")
            a.set(title=f"{title}: {lab}", xlabel="x (mm)", ylabel=lab)
            a.legend(fontsize=6, loc="best")
    fig.tight_layout()
    return fig


def loading_ppc():
    # The discontinuity case (n x20, v +V0 -> -V0, kT 4 kT0 -> kT0) at 4, 16,
    # 64, 256 per cell: the noise shrinks as 1 / sqrt(ppc) around the same
    # expected profiles (rms of (code - expected) / s.d. near 1 at every ppc).
    # Figure: one row per ppc, columns n, u_x, kT.
    case = "discontinuity in n, v and T"
    ppcs = [4, 16, 64, 256]
    deps = [measure.loader_deposit(case, ppc) for ppc in ppcs]
    rows = [(f"{case}, {ppc} per cell (64 cells): rms of (code - expected) / s.d., worst of n, u, kT",
             max((d["rms"][m] for m in d["rms"]), key=lambda v: abs(v - 1)), None, None) for ppc, d in zip(ppcs, deps)]
    return compare(numerics=rows), loading_figure(deps, [f"{ppc} per cell" for ppc in ppcs])
