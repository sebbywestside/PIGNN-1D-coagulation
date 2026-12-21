
"""Three-species coagulation transported by a supplied 1-D flow.

    d(A H)/dt + d(Q H - A D dH/dx)/dx = A R_H + S_wall
    d(A G)/dt + d(Q G - A D dG/dx)/dx = A R_G
    dF/dt                              = R_F

Thrombin H is catalytic, fibrinogen G is consumed, fibrin F accumulates in
place and is not transported:

    R_H = 0,   R_G = -2 kappa H G,   R_F = +2 kappa H G

the scheme used in the group's neural-closure work.  Concentrations are
normalised, not calibrated kinetics.  Thrombin enters through a localised
wall source, representing an injured endothelium at the lesion; its strength
scales with wall area, so S_wall = j * 2 pi R per unit length.

Advection reuses transport1d (upwind + MUSCL + SSP-RK2); diffusion is an
explicit central flux on the faces.
"""
import numpy as np
import transport1d as T


def face_area(A):
    return np.concatenate(([A[0]], 0.5*(A[:-1]+A[1:]), [A[-1]]))


def diff_flux(C, A, D, dx, gl, gr):
    """-A D dC/dx at the N+1 faces."""
    Ce = np.concatenate(([gl], C, [gr]))
    return -face_area(A)*D*(Ce[1:]-Ce[:-1])/dx


def rhs_species(C, A, Qf, D, dx, c_in, source):
    """d(A C)/dt for one transported species."""
    gl, gr = T.ghost_values(C, Qf, c_in, c_in)
    left, right = T.muscl_faces(C, gl, gr)
    F = T.upwind_flux(Qf, left, right) + diff_flux(C, A, D, dx, gl, gr)
    out = -(F[1:]-F[:-1])/dx
    return out if source is None else out + source


def step(H, G, Fb, A_old, A_new, Qf, dx, dt, D, kappa, Swall, G_in):
    """SSP-RK2 on (A H, A G) with the reaction, forward Euler on fibrin."""
    AH, AG = A_old*H, A_old*G

    def deriv(h, g, a):
        react = 2.0*kappa*h*g*a            # per unit length, in A*C units
        dH = rhs_species(h, a, Qf, D, dx, 0.0, Swall)
        dG = rhs_species(g, a, Qf, D, dx, G_in, -react)
        return dH, dG

    k1H, k1G = deriv(H, G, A_old)
    H1, G1 = (AH + dt*k1H)/A_new, (AG + dt*k1G)/A_new
    k2H, k2G = deriv(H1, G1, A_new)
    Hn = (AH + 0.5*dt*(k1H+k2H))/A_new
    Gn = (AG + 0.5*dt*(k1G+k2G))/A_new
    Fn = Fb + dt*2.0*kappa*0.5*(H*G + Hn*Gn)
    return Hn, Gn, Fn


def stable_dt(Qf, A, dx, D, cfl=0.4):
    u = np.abs(Qf[1:-1])/np.minimum(A[:-1], A[1:])
    dt_adv = cfl*dx/max(u.max(), 1e-12)
    dt_dif = 0.25*dx*dx/max(D, 1e-30)
    return min(dt_adv, dt_dif)
