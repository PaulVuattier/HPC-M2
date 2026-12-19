# Linear stability of the 1D hybrid PIC step (von Neumann analysis).
#
# A small perturbation of one Fourier mode, exp(i k x), is followed through
# one time step of the code. Everything is linear in the perturbation, so
# one step multiplies the mode by a factor G (or a matrix whose largest
# eigenvalue is G). |G| > 1: the mode grows at every step, the run is
# unstable; |G| = 1: the mode only oscillates.
#
# Two waves are analysed, each alone:
#   whistler      B0 along k (x), electrons carry the current (Hall term)
#   compressional B0 across k (z), ions and magnetic pressure (magnetosonic)
# Theory for two steps: the explicit step (E from the old B^n, not in the
# code: it grows at every dt, the reason the code uses ICN) and the 3-step
# ICN of the code. Measure: the code itself, one mode seeded in a cold quiet
# plasma, through pypic.

import numpy as np

from pictools import M, Q, pypic

MU0, ELEM = pypic.MU0, pypic.ELEM


def k_mode(m, nx, dx):
    # wavenumber of mode m (m wavelengths in the box)
    return 2 * np.pi * m / (nx * dx)


def k_eff(k, dx):
    # what the one-cell difference (f[i+1] - f[i]) / dx gives for exp(i k x):
    # i k_eff, with k_eff = (2 / dx) sin(k dx / 2)
    return 2 * np.sin(k * dx / 2) / dx


# --- whistler ----------------------------------------------------------------

def whistler_omega(n0, B0x, k, dx):
    # whistler frequency on the grid: w = B0x k_eff^2 / (mu0 e n0)
    return abs(B0x) * k_eff(k, dx)**2 / (MU0 * ELEM * n0)


def whistler_G_icn(n0, B0x, k, dx, dt):
    # 3-step ICN (pic_step.hpp icn_step), ions fixed: E is linear in B, so each
    # stage is B^n + dt L(B), L with eigenvalue i w. With a = i w dt:
    #   B_p1 = (1 + a) B,  B_p2 = (1 + a + a^2/2) B,  B^{n+1} = (1 + a + a^2/2 + a^3/4) B
    #   |G|^2 = 1 - (w dt)^4 / 4 + (w dt)^6 / 16: <= 1 up to w dt = 2 (damping ~ (w dt)^4 / 8)
    a = 1j * whistler_omega(n0, B0x, k, dx) * dt
    return abs(1 + a + a**2 / 2 + a**3 / 4)


# --- compressional (magnetosonic) wave ---------------------------------------

def compressional_matrix(n0, B0, k, dx, dt):
    # One explicit step (theory only), linearised for a cold ion fluid with
    # B0 along z and the mode along x. State: ion velocity (ux, uy), ion
    # displacement xi, dBz, and the stored fields (Ex at mid-cells, Ey at
    # nodes). Order: gather -> Boris -> deposit -> Ohm (with B^n) -> Faraday.
    # CIC: factor sinc^2(k dx / 2) for the gather and for the deposit.
    S = np.sinc(k * dx / (2 * np.pi))**2                # gather and deposit factor
    K = k_eff(k, dx)
    h = Q * dt / (2 * M)
    t = h * B0
    s = 2 * t / (1 + t * t)

    def ohm_ex(udy, b):
        # Ex at the nodes, then averaged onto the mid-cells (cos(k dx / 2))
        jy = -1j * K * b / MU0
        exn = -udy * B0 + jy * B0 / (ELEM * n0)
        return np.cos(k * dx / 2) * exn

    def step(state):
        ux, uy, xi, b, Ex, Ey = state
        ex, ey = S * Ex, S * Ey                              # gather
        vx, vy = ux + h * ex, uy + h * ey                    # half kick
        px, py = vx + vy * t, vy - vx * t                    # rotation about z
        vx, vy = vx + py * s, vy - px * s
        ux2, uy2 = vx + h * ex, vy + h * ey                  # half kick
        xi2 = xi + dt * (ux + ux2) / 2                       # two half drifts
        udx, udy = S * ux2, S * uy2                          # deposit (cold electrons: n not needed)
        Ey2 = udx * B0                                       # Ohm: Ey = u_x B0
        b2 = b - dt * 1j * K * Ey2                           # Faraday: dBz/dt = -dEy/dx
        Ex2 = ohm_ex(udy, b)
        return np.array([ux2, uy2, xi2, b2, Ex2, Ey2])

    return np.array([step(e) for e in np.eye(6, dtype=complex)]).T


def compressional_G(n0, B0, k, dx, dt):
    # explicit step (theory only): largest |eigenvalue| of the one-step matrix
    A = compressional_matrix(n0, B0, k, dx, dt)
    return np.abs(np.linalg.eigvals(A)).max()


# --- measurement on the code -------------------------------------------------

def measure_G(wave, n0, m, dt, B0=1.0, nx=64, dx=1e-4, ppc=64, steps=5000, eps=1e-8):
    # Seed one mode (m wavelengths in the box) in a cold, quiet, uniform
    # plasma, run the code, and return the growth factor per step of that
    # mode, fitted on the second half of the recorded steps.
    #   wave="whistler":      B0 along x, dBy seeded, ions made immobile
    #                         (mass x 1e12) so only the Hall term acts.
    #                         Amplitude sqrt(|dBy_k|^2 + |dBz_k|^2): constant
    #                         for a whistler that neither grows nor decays.
    #   wave="compressional": B0 along z, dBz seeded, ions free. Amplitude
    #                         from the wave energy |dBz_k|^2 / (2 mu0) +
    #                         rho |ux_k|^2 / 2, which does not oscillate.
    # Recording stops when the other modes (seeded by rounding errors, and
    # growing faster if they are shorter) reach 1% of the seeded one, or
    # when the mode has grown 1e4 times (still linear: 1e-4 T).
    along = (B0, 0.0, 0.0) if wave == "whistler" else (0.0, 0.0, B0)
    g = pypic.Grid1D(nx, dx)
    g.set_uniform((0, 0, 0), along)
    xn = np.arange(nx) * dx                           # n, u live at the nodes
    xm = xn + 0.5 * dx                                # By, Bz live at mid-cells
    k = k_mode(m, nx, dx)
    B = g.B
    B[1 if wave == "whistler" else 2] += eps * np.sin(k * xm)
    g.B = B
    p = pypic.load(g, np.full(nx, n0), np.zeros((3, nx)), np.zeros(nx), ppc=ppc, quiet=True)
    if wave == "whistler":
        p[:, 1] *= 1e12
    sim = pypic.Hybrid1D(g, p, dt)
    ph_m, ph_n = np.exp(-1j * k * xm), np.exp(-1j * k * xn)
    rho = n0 * M
    amp = []
    for _ in range(steps):
        dB = sim.grid.B - np.array(along)[:, None]
        by, bz = dB[1] @ ph_m * 2 / nx, dB[2] @ ph_m * 2 / nx
        if wave == "whistler":
            a = np.hypot(abs(by), abs(bz))
            rest = np.sqrt(max((dB[1]**2 + dB[2]**2).sum() * 2 / nx - a**2, 0.0))
        else:
            ux = sim.grid_table()["vx"]
            u = ux @ ph_n * 2 / nx
            a = np.sqrt(abs(bz)**2 / (2 * MU0) + rho * abs(u)**2 / 2)
            rest = np.sqrt(max(((dB[2]**2).sum() / (2 * MU0) + rho * (ux**2).sum() / 2) * 2 / nx - a**2, 0.0))
        if amp and (rest > 0.01 * a or a > 1e4 * amp[0]):
            break
        amp.append(a)
        sim.step(1)
    amp = np.array(amp)[len(amp) // 2:]
    return np.exp(np.polyfit(np.arange(len(amp)), np.log(amp), 1)[0])


