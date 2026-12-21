# Verification for transport1d. Run: python3 test_transport.py
#
# Three checks:
#   1. free-stream preservation  a uniform C must stay uniform exactly
#   2. convergence               against an exactly advected Gaussian
#   3. numerical diffusivity     measured, and compared with the physics
#
# Check 3 is the one that decides the scheme. First-order upwind carries a
# numerical diffusivity near u*dx/2, which here is orders of magnitude above a
# coagulation protein's own diffusivity, so it would swamp exactly the effect
# the project is trying to resolve.

import numpy as np

import transport1d as T

L, A0, U, SIG = 0.06, 1.1e-3, 0.3, 0.004
T_END = 0.1


def grid(n):
    xf = np.linspace(0, L, n + 1)
    return xf, 0.5 * (xf[:-1] + xf[1:])


def uniform_flow(n, u=U):
    return (lambda tt: np.full(n, A0)), (lambda tt: np.full(n + 1, u * A0))


def gaussian(xc, centre, sig=SIG):
    return np.exp(-((xc - centre) ** 2) / (2 * sig ** 2))


def variance(c, xc):
    m = c.sum()
    mu = (c * xc).sum() / m
    return (c * (xc - mu) ** 2).sum() / m


def test_free_stream():
    print("1. free-stream preservation (uniform C must stay uniform)")
    t = np.linspace(0, T_END, 51)
    worst = 0.0
    for u in [U, -U]:
        for order in [1, 2]:
            n = 200
            xf, _ = grid(n)
            A_of, Q_of = uniform_flow(n, u)
            C = T.solve2(xf, t, A_of, Q_of, np.ones(n),
                         c_in_left=1.0, c_in_right=1.0, order=order)
            err = np.abs(C - 1).max()
            worst = max(worst, err)
            print(f"   u = {u:+.1f} m/s, order {order}:  max |C - 1| = {err:.2e}")
    assert worst < 1e-12, "uniform state not preserved"


def test_convergence():
    print("\n2. Gaussian advected in steady uniform flow, max error vs exact")
    t = np.linspace(0, T_END, 51)
    print(f'   {"N":>6s} {"dx (mm)":>9s} {"order 1":>10s} {"order 2":>10s}')
    last = {}
    for n in [100, 200, 400, 800]:
        xf, xc = grid(n)
        A_of, Q_of = uniform_flow(n)
        C0 = gaussian(xc, 0.02)
        exact = gaussian(xc, 0.02 + U * t[-1])
        errs = {}
        for order in [1, 2]:
            C = T.solve2(xf, t, A_of, Q_of, C0, order=order)
            errs[order] = np.abs(C[-1] - exact).max()
        print(f"   {n:6d} {L / n * 1e3:9.3f} {errs[1]:10.4f} {errs[2]:10.4f}")
        last[n] = errs
    assert last[800][2] < last[100][2] / 8, "second order not converging"
    assert last[800][2] < last[800][1], "second order should beat first"


def test_numerical_diffusion():
    print("\n3. effective numerical diffusivity, from the variance growth")
    print("   sigma^2(t) = sigma0^2 + 2 D t")
    t = np.linspace(0, T_END, 51)
    print(f'   {"N":>6s} {"dx (mm)":>9s} {"D order 1":>13s} {"D order 2":>13s}')
    for n in [200, 800]:
        xf, xc = grid(n)
        A_of, Q_of = uniform_flow(n)
        C0 = gaussian(xc, 0.015)
        row = []
        for order in [1, 2]:
            C = T.solve2(xf, t, A_of, Q_of, C0, order=order)
            row.append((variance(C[-1], xc) - variance(C[0], xc)) / (2 * t[-1]))
        print(f"   {n:6d} {L / n * 1e3:9.3f} {row[0]:13.3e} {row[1]:13.3e}")

    print("\n   for comparison")
    print("     coagulation protein in plasma        ~1e-11 to 1e-10 m^2/s")
    print("     diffusivity used in gp52-neural-closure    2e-4 m^2/s")
    print(f"     first order on the PIGNN's own grid"
          f" (dx = {L / 9 * 1e3:.2f} mm): {U * (L / 9) / 2:.2e} m^2/s")


def test_mass_conservation():
    print("\n4. mass conservation with no flux through either end")
    n = 200
    xf, xc = grid(n)
    dx = xf[1] - xf[0]
    t = np.linspace(0, T_END, 51)
    A_of = lambda tt: np.full(n, A0)
    Q_of = lambda tt: np.zeros(n + 1)        # closed vessel
    C0 = gaussian(xc, 0.03)
    C = T.solve2(xf, t, A_of, Q_of, C0, order=2)
    m0 = T.total_solute(C[0], A_of(0), dx)
    m1 = T.total_solute(C[-1], A_of(0), dx)
    print(f"   total A*C at t=0   {m0:.6e}")
    print(f"   total A*C at t=end {m1:.6e}   relative change {abs(m1 - m0) / m0:.2e}")
    assert abs(m1 - m0) / m0 < 1e-12


if __name__ == "__main__":
    test_free_stream()
    test_convergence()
    test_numerical_diffusion()
    test_mass_conservation()
    print("\nall checks passed")
