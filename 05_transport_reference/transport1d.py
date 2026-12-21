# Reference solver for passive scalar transport in a compliant 1-D vessel.
#
#     d(AC)/dt + d(QC)/dx = S
#
# Finite volume, cell-centred C, upwind fluxes, explicit in time with CFL
# substepping. Handles flow reversal, which matters here: u at the inlet of
# Sen's single-artery case runs from -0.04 to +0.43 m/s over a cycle.
#
# The flow (A, Q) is supplied, not solved. Nektar1D gives flow but no
# concentration, so this fills the gap for validating the PIGNN's transport.

import numpy as np


def upwind_flux(Q_face, C_left, C_right):
    """QC at a face, taking C from whichever side the flow comes from."""
    return np.where(Q_face >= 0.0, Q_face * C_left, Q_face * C_right)


def ghost_values(C, Q_face, c_in_left, c_in_right):
    """Inflow gets the prescribed concentration, outflow a zero gradient."""
    left = c_in_left if Q_face[0] >= 0.0 else C[0]
    right = c_in_right if Q_face[-1] < 0.0 else C[-1]
    return left, right


def step(C, A_old, A_new, Q_face, dx, dt, source=None,
         c_in_left=0.0, c_in_right=0.0):
    """One explicit step. A at cell centres, Q at the N+1 faces."""
    gl, gr = ghost_values(C, Q_face, c_in_left, c_in_right)
    C_ext = np.concatenate(([gl], C, [gr]))
    F = upwind_flux(Q_face, C_ext[:-1], C_ext[1:])

    AC = A_old * C - dt / dx * (F[1:] - F[:-1])
    if source is not None:
        AC = AC + dt * source
    return AC / A_new


def max_cfl(Q_face, A, dx, dt):
    u = np.abs(Q_face[1:-1]) / np.minimum(A[:-1], A[1:])
    return float(u.max() * dt / dx) if u.size else 0.0


def solve(x_faces, t, A_of, Q_of, C0, source_of=None,
          c_in_left=0.0, c_in_right=0.0, cfl=0.4):
    """March C over the times in t.

    x_faces  cell faces, length N+1
    A_of(tt) cross-section at the N cell centres
    Q_of(tt) flow rate at the N+1 faces
    C0       initial concentration at the cell centres
    source_of(tt) optional source, units of A*C per second, at cell centres

    Returns C at every time in t, shape (len(t), N).
    """
    dx = x_faces[1] - x_faces[0]
    C = np.array(C0, dtype=float)
    out = np.empty((len(t), C.size))
    out[0] = C

    for n in range(1, len(t)):
        t0, t1 = t[n - 1], t[n]
        span = t1 - t0

        # substep so the explicit scheme stays stable through the cycle
        probe = max_cfl(Q_of(t0), A_of(t0), dx, span)
        nsub = max(1, int(np.ceil(probe / cfl)))
        dt = span / nsub

        for k in range(nsub):
            ta, tb = t0 + k * dt, t0 + (k + 1) * dt
            C = step(C, A_of(ta), A_of(tb), Q_of(ta), dx, dt,
                     None if source_of is None else source_of(ta),
                     c_in_left, c_in_right)
        out[n] = C
    return out


def total_solute(C, A, dx):
    """Integral of A*C over the vessel."""
    return float((A * C).sum() * dx)


# ---------------------------------------------------------------- second order
# First-order upwind carries a numerical diffusivity of about u*dx/2, which for
# this vessel is many orders of magnitude above a coagulation protein's real
# diffusivity. A reference solver has to stay well under the physics it is used
# to judge, so the default is MUSCL with a minmod limiter and SSP-RK2 in time.

def minmod(a, b):
    return np.where(a * b <= 0.0, 0.0, np.where(np.abs(a) < np.abs(b), a, b))


def muscl_faces(C, gl, gr):
    """Left and right states at every face, from limited linear slopes."""
    C_ext = np.concatenate(([gl, gl], C, [gr, gr]))
    slope = minmod(C_ext[1:-1] - C_ext[:-2], C_ext[2:] - C_ext[1:-1]) * 0.5
    C_lo, C_hi = C_ext[1:-1] - slope, C_ext[1:-1] + slope   # over cells + ghosts
    return C_hi[:-1], C_lo[1:]                              # left, right of each face


def rhs(C, A_t, Q_face, dx, source, c_in_left, c_in_right, order):
    gl, gr = ghost_values(C, Q_face, c_in_left, c_in_right)
    if order == 1:
        C_ext = np.concatenate(([gl], C, [gr]))
        left, right = C_ext[:-1], C_ext[1:]
    else:
        left, right = muscl_faces(C, gl, gr)
    F = upwind_flux(Q_face, left, right)
    out = -(F[1:] - F[:-1]) / dx
    return out if source is None else out + source


def step2(C, A_old, A_new, Q_face, dx, dt, source=None,
          c_in_left=0.0, c_in_right=0.0, order=2):
    """SSP-RK2 on the conserved variable A*C."""
    AC = A_old * C
    k1 = rhs(C, A_old, Q_face, dx, source, c_in_left, c_in_right, order)
    C1 = (AC + dt * k1) / A_new
    k2 = rhs(C1, A_new, Q_face, dx, source, c_in_left, c_in_right, order)
    return (AC + 0.5 * dt * (k1 + k2)) / A_new


def solve2(x_faces, t, A_of, Q_of, C0, source_of=None,
           c_in_left=0.0, c_in_right=0.0, cfl=0.4, order=2):
    """As solve(), but second order in space and time by default."""
    dx = x_faces[1] - x_faces[0]
    C = np.array(C0, dtype=float)
    out = np.empty((len(t), C.size))
    out[0] = C
    for n in range(1, len(t)):
        t0, span = t[n - 1], t[n] - t[n - 1]
        nsub = max(1, int(np.ceil(max_cfl(Q_of(t0), A_of(t0), dx, span) / cfl)))
        dt = span / nsub
        for k in range(nsub):
            ta, tb = t0 + k * dt, t0 + (k + 1) * dt
            C = step2(C, A_of(ta), A_of(tb), Q_of(ta), dx, dt,
                      None if source_of is None else source_of(ta),
                      c_in_left, c_in_right, order)
        out[n] = C
    return out
