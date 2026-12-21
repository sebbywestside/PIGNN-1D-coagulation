
"""Forward 1-D blood flow solver for the single-artery case.

Solves  dA/dt + dQ/dx = 0
        dQ/dt + d(alpha Q^2/A + beta A^1.5/(3 rho))/dx = S
with the tube law P = p_ext + beta(x) (sqrt(A) - sqrt(A0(x))).

MUSCL reconstruction (minmod) + Rusanov flux + SSP-RK2, and a well-balanced
source so a vessel at rest over a stenosis stays at rest.  Parameters and the
stiffness law are Sen's, so the solver and the PIGNN residual share one set of
equations.

Forward Euler does not converge with a second-order reconstruction (the error
sits at 1.5e-3 at every resolution), hence SSP-RK2 throughout.

run() returns the face mass fluxes alongside A and Q.  Transport driven by
those fluxes inherits this solver's discrete continuity exactly; driven by
A and Q interpolated in time it does not, and a uniform concentration is then
not preserved.
"""
import math

import numpy as np

rho, alpha, mu = 1060.0, 1.33, 0.0025
Kr    = -2.0 * alpha * mu * math.pi / rho / (alpha - 1.0)
p_ext = 9.986e3
LEN, SLOPE, R_IN = 0.06, -0.0033667, 0.018206


def geometry(x, severity=0.0, x_s=0.030, sigma=0.005, fixed_wall=False):
    """Baseline taper with an optional Gaussian narrowing of the area.

    severity    fractional area reduction at the throat
    fixed_wall  False: Eh follows the local radius by Sen's law, so the wall
                material tracks the narrowing.  True: Eh keeps its healthy
                profile, a healthy wall around a smaller lumen.
    """
    R_base = SLOPE * x + R_IN
    A_base = 3.14 * R_base**2
    A0 = A_base * (1.0 - severity * np.exp(-0.5 * ((x - x_s) / sigma)**2))
    R0 = np.sqrt(A0 / 3.14)
    R_wall = R_base if fixed_wall else R0
    Eh = 0.1 * (3e6 * np.exp(-900 * R_wall) + 489871.1841) * R_wall
    return A0, (4 / 3) * 1.772 * (Eh / A0)


def wavespeed(A, beta):
    return np.sqrt(beta * np.sqrt(A) / (2.0 * rho))


def eigmax(A, Q, beta):
    u = Q / A
    d = np.sqrt(np.maximum(wavespeed(A, beta)**2 + alpha * (alpha - 1.0) * u * u, 0.0))
    return np.maximum(np.abs(alpha * u + d), np.abs(alpha * u - d))


def pressure(A, A0, beta):
    return p_ext + beta * (np.sqrt(A) - np.sqrt(A0))


def _flux(A, Q, beta):
    return Q, alpha * Q * Q / A + (beta / (3.0 * rho)) * A**1.5


def _minmod(a, b):
    return np.where(a * b <= 0, 0.0, np.where(np.abs(a) < np.abs(b), a, b))


def _muscl(q):
    d = _minmod(q[1:-1] - q[:-2], q[2:] - q[1:-1])
    return (np.concatenate([q[:1], q[1:-1] + 0.5 * d]),
            np.concatenate([q[1:-1] - 0.5 * d, q[-1:]]))


def _source(A, Q, A0, beta, dx):
    """Well-balanced: cancels the flux divergence at rest."""
    bx, a0x = np.gradient(beta, dx), np.gradient(A0, dx)
    return ((bx / (3.0 * rho)) * A**1.5
            - (A / rho) * (np.sqrt(A) - np.sqrt(A0)) * bx
            + (A * beta / (2.0 * rho * np.sqrt(A0))) * a0x
            + Kr * (Q / A))


def step(A, Q, A0, beta, dx, dt, ghost):
    """One forward-Euler stage.  Returns the new state and the face mass flux."""
    A_gL, Q_gL, A_gR, Q_gR = ghost
    Ae = np.concatenate([[A_gL], A, [A_gR]])
    Qe = np.concatenate([[Q_gL], Q, [Q_gR]])
    be = np.concatenate([beta[:1], beta, beta[-1:]])
    AL, AR = _muscl(Ae); QL, QR = _muscl(Qe); bL, bR = _muscl(be)
    FA_L, FQ_L = _flux(AL, QL, bL)
    FA_R, FQ_R = _flux(AR, QR, bR)
    a = np.maximum(eigmax(AL, QL, bL), eigmax(AR, QR, bR))
    FA = 0.5 * (FA_L + FA_R) - 0.5 * a * (AR - AL)
    FQ = 0.5 * (FQ_L + FQ_R) - 0.5 * a * (QR - QL)
    return (A - dt / dx * (FA[1:] - FA[:-1]),
            Q - dt / dx * (FQ[1:] - FQ[:-1]) + dt * _source(A, Q, A0, beta, dx),
            FA)


def _eig_end(Ai, Qi, bi):
    u = Qi / Ai
    c = wavespeed(Ai, bi)
    d = math.sqrt(max(c * c + alpha * (alpha - 1.0) * u * u, 0.0))
    return u, alpha * u + d, alpha * u - d


def ghost_velocity(A, Q, beta, u_in, u_out):
    """Both ends prescribed, area from the outgoing characteristic.

    Coefficients are frozen at the adjacent interior cell, consistent with
    alpha != 1.  Note this leaves the vessel's mean volume unconstrained: with
    boundary data that does not close mass over a cycle the volume drifts
    without bound.  Use a Windkessel outlet for a forward run.
    """
    u1, _, lam_m = _eig_end(A[0], Q[0], beta[0])
    k = lam_m - 2.0 * alpha * u1
    A_gL = (k * A[0] + Q[0]) / (k + u_in)
    uN, lam_p, _ = _eig_end(A[-1], Q[-1], beta[-1])
    kN = lam_p - 2.0 * alpha * uN
    A_gR = (kN * A[-1] + Q[-1]) / (kN + u_out)
    return A_gL, u_in * A_gL, A_gR, u_out * A_gR


def ghost_windkessel(A, Q, beta, A0, u_in, Pc, R1):
    """Inlet velocity prescribed; outlet a 3-element Windkessel.

    Outgoing characteristic   Qg = m - k Ag,  m = k A_N + Q_N
    Windkessel                beta (sqrt(Ag) - sqrt(A0)) = Pc + R1 Qg
    solved for Ag by Newton from the interior state.
    """
    u1, _, lam_m = _eig_end(A[0], Q[0], beta[0])
    k = lam_m - 2.0 * alpha * u1
    A_gL = (k * A[0] + Q[0]) / (k + u_in)

    uN, lam_p, _ = _eig_end(A[-1], Q[-1], beta[-1])
    kN = lam_p - 2.0 * alpha * uN
    m = kN * A[-1] + Q[-1]
    b, s0 = beta[-1], math.sqrt(A0[-1])
    ag = A[-1]
    for _ in range(40):
        f = b * (math.sqrt(ag) - s0) - Pc - R1 * (m - kN * ag)
        fp = b / (2.0 * math.sqrt(ag)) + R1 * kN
        d = f / fp
        if ag - d <= 0.0:
            d = 0.5 * ag
        ag -= d
        if abs(d) < 1e-18 * ag:
            break
    return A_gL, u_in * A_gL, ag, m - kN * ag


def run(severity, u_in_t, t_grid, ncyc=8, N=200, cfl=0.4, fixed_wall=False,
        u_out_t=None, wk=None, Pc0=0.0):
    """March ncyc repeats of t_grid and record the final cycle.

    u_in_t(t)   inlet velocity
    u_out_t(t)  outlet velocity, for a prescribed-velocity outlet
    wk          (R1, R2, C) for a 3-element Windkessel outlet instead
    Pc0         initial compliance pressure, Pa

    Returns x, A0, beta, t, A, Q, flux.  flux has N+1 columns: the face mass
    flux averaged over the interval ending at that time.
    """
    if (wk is None) == (u_out_t is None):
        raise ValueError("give exactly one of u_out_t or wk")
    dx = LEN / N
    x = (np.arange(N) + 0.5) * dx
    A0, beta = geometry(x, severity, fixed_wall=fixed_wall)
    A, Q = A0.copy(), np.zeros(N)
    Pc = Pc0
    per = t_grid[-1] - t_grid[0]
    t0 = t_grid[0]

    times, Af, Qf, Ff = [], [], [], []
    facc, tacc = np.zeros(N + 1), 0.0
    t = t0

    for cyc in range(ncyc):
        keep = cyc == ncyc - 1
        for k in range(len(t_grid)):
            target = t0 + cyc * per + (t_grid[k] - t0)
            while t < target - 1e-12:
                dt = min(cfl * dx / eigmax(A, Q, beta).max(), target - t)
                if wk is None:
                    g1 = ghost_velocity(A, Q, beta, u_in_t(t), u_out_t(t))
                else:
                    g1 = ghost_windkessel(A, Q, beta, A0, u_in_t(t), Pc, wk[0])
                A1, Q1, F1 = step(A, Q, A0, beta, dx, dt, g1)
                k1 = (g1[3] - Pc / wk[1]) / wk[2] if wk else 0.0
                if wk is None:
                    g2 = ghost_velocity(A1, Q1, beta, u_in_t(t + dt), u_out_t(t + dt))
                else:
                    g2 = ghost_windkessel(A1, Q1, beta, A0, u_in_t(t + dt),
                                          Pc + dt * k1, wk[0])
                A2, Q2, F2 = step(A1, Q1, A0, beta, dx, dt, g2)
                if wk is not None:
                    k2 = (g2[3] - (Pc + dt * k1) / wk[1]) / wk[2]
                    Pc = Pc + 0.5 * dt * (k1 + k2)
                A, Q = 0.5 * (A + A2), 0.5 * (Q + Q2)
                facc += 0.5 * (F1 + F2) * dt
                tacc += dt
                t += dt
            if keep:
                times.append(t); Af.append(A.copy()); Qf.append(Q.copy())
                Ff.append(facc / tacc if tacc > 0 else np.zeros(N + 1))
            facc, tacc = np.zeros(N + 1), 0.0

    return (x, A0, beta, np.array(times),
            np.array(Af), np.array(Qf), np.array(Ff))
