# YAML configuration: test cases (tests/cases/*.yaml) and simulation runs
# (runs/*.yaml), read in Python and run through pypic.
#
# A run file describes one simulation:
#
#   grid:   {nx: 64, dx: 1e-4}                   # 1D: fields vary along x
#   time:   {dt: 1e-10, steps: 2000, stride: 20}
#   fields: {E: [0, 0, 0], B: [0, 0, 1]}          # at t = 0: numbers, or expressions
#   electrons: {kTe: 0}                           # isothermal electrons (J)
#   freeze: none                                  # none | E | B | EB
#   deposit: {shape: cic, weight: number, smooth: 0}   # optional, these are the defaults
#   plasma:                                       # one entry per ion species
#     - species: proton                           # or q: .., m: ..
#       ppc: 20                                   # particles per cell
#       n: 1e24                                   # density (m^-3)
#       v: [0, 0, 0]                              # bulk velocity (m/s)
#       kT: 10 * eV                               # temperature (J)
#       quiet: false                              # evenly spaced positions
#       seed: 0
#
# n, each component of v, and kT are numbers or expressions of the cell
# centre x, with: sin cos exp sqrt tanh pi, the box length Lx, the box
# wavenumber kx = 2 pi / Lx, eV (1 eV in J), Q, M (proton), ME.
# Each component of E and B may be an expression too, of the position where
# that component is stored on the Yee grid (gridlayout.hpp). Bx must be
# uniform (div B = dBx/dx = 0).
# Expressions may also use where(condition, a, b) and abs, e.g. a jump:
# n: 1e24 * where(x < 0.5 * Lx, 0.1, 2.0).
# Profile presets (the cases of pic_tests.ipynb sections 3 and 6): in a
# species entry, "profile: <name>" with n0, v0, kT0 fills n, v and kT with
# the formulas of profile_formulas() (keys given explicitly win); for the
# two-Gaussian profiles, background: 0.1 adds 0.1 n0 between the bumps (the
# pure profile falls to ~4e-6 n0 there, below the density floor of Ohm's law,
# and blows up; with 0.1 the energy stays within ~4%).
# Velocity distribution: "distribution: maxwellian" (default) or "two beams":
# half of the particles of each cell shifted by +beam, half by -beam along
# beam_dir (x, y or z), on top of the Maxwellian of v and kT (default beam:
# 3 sqrt(kT0 / m), as in section 3; without kT0, the mean of kT).
# Several species: their particles follow each other in the particle array,
# in the order of the entries.
# deposit: how the particles are summed onto the grid (moments.hpp):
#   shape  cic (linear, 2 nodes) | tsc (quadratic, 3 nodes; the gather uses
#          the same shape)
#   weight number (n counts particles: right for ions of charge +e only) |
#          charge (n = electron density sum (q/e) w, u charge-weighted:
#          right for any ion charge, docs/BUGS.txt A.4)
#   smooth passes of the 1-2-1 binomial filter on n and n u (0 = none)

import re
import warnings
from pathlib import Path

import numpy as np
import yaml

from pictools import M, Q, pypic

ME = 9.1093837015e-31                            # electron mass (kg)
EV = 1.602176634e-19                             # 1 eV in J

SPECIES = {                                      # name: (charge (C), mass (kg))
    "proton": (Q, M),
    "antiproton": (-Q, M),
    "alpha": (2 * Q, 4 * M),
    "oxygen ion": (Q, 16 * M),
    "electron": (-Q, ME),
}


class Loader(yaml.SafeLoader):
    # SafeLoader, plus numbers like 1e24 or 3e-12 read as floats (plain YAML 1.1
    # reads them as strings: it wants 1.0e+24)
    pass


Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)[eE][-+]?[0-9]+$"),
    list("-+0123456789."))


def load_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=Loader)


def load_cases(file, section):
    # the test cases of one section of tests/cases/<file>: {name: {parameters}}
    return load_yaml(Path(__file__).resolve().parent.parent / "tests" / "cases" / file)[section]


def charge_mass(entry):
    # (q, m) from "species: name", or from explicit "q:" and "m:"
    if "species" in entry:
        if entry["species"] not in SPECIES:
            raise ValueError(f"unknown species '{entry['species']}' (known: {', '.join(SPECIES)})")
        return SPECIES[entry["species"]]
    return float(entry["q"]), float(entry["m"])


def evaluate(expr, **variables):
    # a number, or an expression of the variables (numpy arrays) and constants
    if not isinstance(expr, str):
        return expr
    names = {"sin": np.sin, "cos": np.cos, "exp": np.exp, "sqrt": np.sqrt, "tanh": np.tanh,
             "where": np.where, "abs": np.abs,
             "pi": np.pi, "eV": EV, "Q": Q, "M": M, "ME": ME, **variables}
    return eval(expr, {"__builtins__": {}}, names)


def check_keys(section, given, allowed):
    unknown = set(given) - set(allowed)
    if unknown:
        raise ValueError(f"{section}: unknown key(s) {sorted(unknown)} (allowed: {sorted(allowed)})")


def load_run(path):
    # read and check a run file; returns the configuration dict
    cfg = load_yaml(path) if isinstance(path, (str, Path)) else dict(path)
    check_keys("run", cfg, {"name", "description", "grid", "time", "fields", "electrons", "freeze", "deposit",
                            "plasma"})
    check_keys("deposit", cfg.get("deposit", {}), {"shape", "weight", "smooth"})
    dep = deposit_options(cfg)
    if dep["shape"] not in ("cic", "tsc"):
        raise ValueError(f"deposit: shape '{dep['shape']}' (allowed: cic, tsc)")
    if dep["weight"] not in ("number", "charge"):
        raise ValueError(f"deposit: weight '{dep['weight']}' (allowed: number, charge)")
    if not (isinstance(dep["smooth"], int) and dep["smooth"] >= 0):
        raise ValueError("deposit: smooth must be a whole number >= 0")
    check_keys("grid", cfg["grid"], {"dim", "nx", "dx"})
    if cfg["grid"].get("dim", 1) != 1:
        raise ValueError("grid: the code is 1D (dim: 1, or leave dim out)")
    check_keys("time", cfg["time"], {"dt", "steps", "stride"})
    check_keys("fields", cfg.get("fields", {}), {"E", "B"})
    check_keys("electrons", cfg.get("electrons", {}), {"kTe"})
    if not isinstance(cfg["plasma"], list) or not cfg["plasma"]:
        raise ValueError("plasma: a list of at least one ion species")
    for entry in cfg["plasma"]:
        check_keys("plasma", entry, {"species", "q", "m", "ppc", "n", "v", "kT", "quiet", "seed",
                                     "profile", "n0", "v0", "kT0", "background", "distribution", "beam",
                                     "beam_dir"})
        if "profile" in entry and entry["profile"] not in PROFILES:
            raise ValueError(f"plasma: unknown profile '{entry['profile']}' (known: {', '.join(PROFILES)})")
        if entry.get("distribution", "maxwellian") not in ("maxwellian", "two beams"):
            raise ValueError("plasma: distribution must be 'maxwellian' or 'two beams'")
        if entry.get("beam_dir", "x") not in ("x", "y", "z"):
            raise ValueError("plasma: beam_dir must be x, y or z")
        if entry.get("distribution") == "two beams" and int(entry["ppc"]) % 2:
            raise ValueError("plasma: two beams need an even ppc (half of each cell in each beam)")
        if dep["weight"] == "number" and charge_mass(entry)[0] != Q:
            warnings.warn("deposit: weight: number is right for ions of charge +e only; "
                          "use weight: charge for this species (docs/BUGS.txt A.4)", stacklevel=2)
    return cfg


def deposit_options(cfg):
    # the deposit section with its defaults filled in
    return {"shape": "cic", "weight": "number", "smooth": 0, **cfg.get("deposit", {})}


def make_grid(grid):
    # pypic grid from the "grid" section; returns (grid, cell-centre variables)
    nx, dx = grid["nx"], grid["dx"]
    g = pypic.Grid1D(nx, dx)
    Lx = nx * dx
    return g, {"x": (np.arange(nx) + 0.5) * dx, "Lx": Lx, "kx": 2 * np.pi / Lx}


def yee_where(g, where, is_e, c):
    # the variables of an expression at the Yee position of component c of E
    # (is_e) or B, instead of the cell centres
    ox = pypic.offset_x_1d(is_e, c)
    return dict(where, x=(np.arange(g.nx) + ox) * where["Lx"] / g.nx)


def set_fields(g, where, fields):
    # E and B at t = 0: uniform when all six are numbers (set_uniform, as
    # before), otherwise each component evaluated at its own Yee position
    E, B = list(fields.get("E", (0, 0, 0))), list(fields.get("B", (0, 0, 1)))
    if not any(isinstance(v, str) for v in E + B):
        g.set_uniform(tuple(float(v) for v in E), tuple(float(v) for v in B))
        return
    shape = g.E.shape[1:]
    for name, comps, is_e in (("E", E, True), ("B", B, False)):
        arr = np.zeros((3, *shape))
        for c in range(3):
            arr[c] = np.broadcast_to(np.asarray(evaluate(comps[c], **yee_where(g, where, is_e, c)),
                                                dtype=float), shape)
        if name == "B" and np.ptp(arr[0]) > 1e-12 * max(np.abs(arr[0]).max(), 1e-300):
            raise ValueError("fields: Bx must be uniform (div B = dBx/dx = 0)")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"fields: {name} is not finite everywhere")
        if is_e:
            g.E = arr
        else:
            g.B = arr


# profile presets: the density shapes of pic_tests.ipynb section 3 (with a
# uniform temperature) and the n, v, T sets of section 6 (measure.shape,
# measure.load_profiles). Gaussians: width 0.05 L.
PROFILES = ["uniform", "Gaussian", "sine", "two Gaussians", "large discontinuity",
            "Gaussian n, uniform T", "sine n, v and T", "two Gaussians, counter-moving",
            "discontinuity in n, v and T"]


def profile_formulas(name, n0=1e24, v0=1e4, kT0="10 * eV", background=0.0):
    # n, v (3) and kT of a preset, as expressions of x. background
    # (x n0) lifts the two-Gaussian profiles off the near-vacuum between the
    # bumps (0 = the notebook's profile)
    num = lambda a: f"{a:.10g}" if not isinstance(a, str) else f"({a})"
    bg = float(evaluate(background))
    n0, v0, kT0 = num(n0), num(v0), num(kT0)
    bump = lambda c: f"exp(-0.5 * ((x - {c} * Lx) / (0.05 * Lx))**2)"
    left = "x < 0.5 * Lx"
    shapes = {"uniform": n0,
              "Gaussian": f"{n0} * (0.2 + {bump(0.5)})",
              "sine": f"{n0} * (1 + 0.5 * sin(kx * x))",
              "two Gaussians": (f"{n0} * ({bg:.10g} + {bump(0.25)} + {bump(0.75)})" if bg
                                else f"{n0} * ({bump(0.25)} + {bump(0.75)})"),
              "large discontinuity": f"{n0} * where({left}, 0.1, 2.0)"}
    jump_v = f"{v0} * where({left}, 1, -1)"
    sets = {"uniform": (shapes["uniform"], "0", kT0),
            "Gaussian": (shapes["Gaussian"], "0", kT0),
            "sine": (shapes["sine"], "0", kT0),
            "two Gaussians": (shapes["two Gaussians"], "0", kT0),
            "large discontinuity": (shapes["large discontinuity"], jump_v, kT0),
            "Gaussian n, uniform T": (shapes["Gaussian"], "0", kT0),
            "sine n, v and T": (shapes["sine"], f"{v0} * cos(kx * x)", f"{kT0} * (1 + 0.5 * cos(kx * x))"),
            "two Gaussians, counter-moving": (shapes["two Gaussians"], jump_v, kT0),
            "discontinuity in n, v and T": (shapes["large discontinuity"], jump_v,
                                            f"{kT0} * where({left}, 4, 1)")}
    n, vx, kT = sets[name]
    return {"n": n, "v": [vx, "0", "0"], "kT": kT}


def with_profile(entry):
    # a species entry with its preset expanded (explicit n, v, kT win)
    if "profile" not in entry:
        return entry
    f = profile_formulas(entry["profile"], entry.get("n0", 1e24), entry.get("v0", 1e4),
                         entry.get("kT0", "10 * eV"), entry.get("background", 0.0))
    return {**entry, "n": entry.get("n", f["n"]), "v": entry.get("v", f["v"]), "kT": entry.get("kT", f["kT"])}


def make_particles(g, where, entry):
    # macro-particles (N, 9) from one "plasma" entry, with pypic.load; cells
    # of zero density get no particles
    entry = with_profile(entry)
    if "n" not in entry:
        raise ValueError("plasma: give n (or a profile)")
    q, m = charge_mass(entry)
    shape = where["x"].shape
    field = lambda expr: np.broadcast_to(np.asarray(evaluate(expr, **where), dtype=float), shape)
    n = field(entry["n"])
    v = np.array([field(c) for c in entry.get("v", [0, 0, 0])])
    kT = field(entry.get("kT", 0.0))
    p = pypic.load(g, n, v, kT, ppc=entry["ppc"], q=q, m=m, seed=entry.get("seed", 0),
                   quiet=entry.get("quiet", False))
    if entry.get("distribution", "maxwellian") == "two beams":
        kT_ref = float(evaluate(entry["kT0"])) if "kT0" in entry else float(kT.mean())
        R = float(evaluate(entry["beam"])) if "beam" in entry else 3 * np.sqrt(kT_ref / m)
        sign = np.where(np.arange(len(p)) % 2 == 0, 1.0, -1.0)       # alternate: half of each cell
        p[:, 5 + "xyz".index(entry.get("beam_dir", "x"))] += sign * R
    return p[p[:, 8] > 0]


def build(cfg):
    # the pypic Hybrid1D object of a run, ready to step
    cfg = load_run(cfg)
    g, where = make_grid(cfg["grid"])
    set_fields(g, where, cfg.get("fields", {}))
    particles = np.concatenate([make_particles(g, where, entry) for entry in cfg["plasma"]])
    return pypic.Hybrid1D(g, particles, cfg["time"]["dt"], kTe=float(evaluate(cfg.get("electrons", {}).get("kTe", 0.0))),
                  freeze=cfg.get("freeze", "none"),
                  **deposit_options(cfg))


def run_config(cfg):
    # run a YAML run file (path) or configuration dict; returns (diag, grid)
    # like run_pic: diagnostics over time, and the final grid
    cfg = load_run(cfg)
    sim = build(cfg)
    diag = sim.run(cfg["time"]["steps"], cfg["time"].get("stride", 1))
    return diag, sim.grid_table()
