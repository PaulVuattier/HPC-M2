# Notebook helpers: tables of checks and figures.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compare(*, physics=(), numerics=()):
    # Table of checks in two parts, as in tests/: physics (the code reproduces
    # the theory of the plasma) and numerics (the values expected from the
    # scheme, with what errors). One row per check: (quantity, code, theory, tol[, unit]).
    #   theory a number: difference = |code - theory| / |theory| (|code - theory|
    #                    when theory = 0), pass when difference <= tol;
    #   theory "< x" / "> x": a bound, pass when code is below / above x;
    #   theory None:     reported value only (no pass / fail);
    #   tol None:        difference to the theory reported, no pass / fail (a known limit).
    out = []
    rows = [("physics", *r) for r in physics] + [("numerics", *r) for r in numerics]
    for part, quantity, code, theory, tol, *unit in rows:
        if isinstance(theory, str):
            op, bound = theory.split()
            diff, ok = np.nan, bool(code < float(bound) if op == "<" else code > float(bound))
        elif theory is None:
            diff, ok = np.nan, None
        else:
            diff = abs(code - theory) / abs(theory) if theory else abs(code - theory)
            ok = None if tol is None else bool(diff <= tol)
        out.append({"part": part, "quantity": quantity, "code": code, "theory": "" if theory is None else theory,
                    "difference": diff, "tolerance": "" if tol is None else tol, "unit": unit[0] if unit else "",
                    "pass": "" if ok is None else ("yes" if ok else "NO")})
    return pd.DataFrame(out).set_index(["part", "quantity"])


FIG_SCALE = 1.35                                 # every figure enlarged by this factor (fonts kept)
FIG_DPI = 200                                    # resolution of the saved figures


def report(table=None, fig=None, save=None):
    # show a result table, then enlarge the figure (FIG_SCALE: more room for
    # the same fonts), save it at FIG_DPI (optional) and show it
    from IPython.display import display
    if table is not None:
        display(table)
    if fig is not None:
        fig.set_size_inches(fig.get_size_inches() * FIG_SCALE)
        fig.tight_layout()
        if save is not None:
            fig.savefig(save, dpi=FIG_DPI, bbox_inches="tight")
        plt.show()
