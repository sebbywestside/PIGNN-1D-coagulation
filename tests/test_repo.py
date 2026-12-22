"""Tests for Seb's work after the baseline ports of Sen's code (commits 1671eb8, 23ef622).

Run from the repo root:  pytest tests
Covers: the zig-zag time-stencil fix (04), the forward solver (06 blood1d), the
coagulation model (06 coag1d), and the PIGNN stenosis set-up (07).  The ports of
Sen's code and Seb's own 05/test_transport.py are not repeated here.
Each test is tagged with its kind in a comment.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for d in ("05_transport_reference", "06_forward_solver_stenosis",
          "04_sen_1artery_torch_port", "07_pignn_stenosis"):
    sys.path.insert(0, str(ROOT / d))

import blood1d as B            
import coag1d as C             
import pignn1_torch as P       
import run_node_sweep as S     
import transport1d as T        


def pulse(period):
    return lambda t: 0.3 * np.sin(np.pi * (t % period) / period) ** 2


def zero(t):
    return 0.0


# zig-zag fix (04)

# regression: The old central time stencil cannot see a step-to-step zig-zag;
# the trapezoid residual that replaced it can.
def test_old_time_stencil_cannot_see_a_zigzag_but_trapezoid_can():
    y = torch.tensor([[(-1.0) ** k for k in range(10)]])
    central = P.d_dt_central(y, 1.0, 1.0, 1.0)[:, 1:-1]
    trapezoid = P.step_residual(y, torch.zeros_like(y), 1.0, 1.0, 1.0)
    assert central.abs().max() == 0.0 and trapezoid.abs().min() > 1.0


# forward solver (06)

# invariant: A vessel at rest must stay at rest: area unchanged, no flow.
# Healthy passes.  Over the 50% stenosis the source term is only balanced to
# truncation error (area drift 2.3e-3, spurious velocity 5.6% of 0.4 m/s at
# N=100), so that case is a strict expected failure until the source is fixed.
@pytest.mark.parametrize("severity", [0.0, pytest.param(0.5, marks=pytest.mark.xfail(
    strict=True, reason="well-balanced source only holds to truncation error over a stenosis"))])
def test_vessel_at_rest_stays_at_rest(severity):
    t = np.linspace(0, 0.02, 5)
    _, A0, _, _, A, Q, _ = B.run(severity, zero, t, ncyc=1, N=100, u_out_t=zero)
    assert np.abs(A - A0).max() / A0.max() < 1e-4
    assert np.abs(Q / A).max() / 0.4 < 2e-3


# convergence: Over the stenosis the rest-state drift must shrink with the grid,
# which shows it is truncation error and not a coding error.
def test_stenosed_rest_drift_shrinks_with_refinement():
    err = []
    for N in (50, 100, 200):
        t = np.linspace(0, 0.02, 5)
        _, A0, *_, A, _, _ = B.run(0.5, zero, t, ncyc=1, N=N, u_out_t=zero)
        err.append(np.abs(A - A0).max() / A0.max())
    assert err[0] > err[1] > err[2] and err[2] < 0.25 * err[0]


# conservation: Volume changes only by the flux through the two ends.
def test_solver_volume_changes_only_by_boundary_flux():
    period, N = 0.05, 100
    t = np.linspace(0, period, 11)
    _, _, _, tt, A, _, F = B.run(0.5, pulse(period), t, ncyc=1, N=N, u_out_t=zero)
    dV = (B.LEN / N) * np.diff(A.sum(axis=1))
    expected = np.diff(tt) * (F[1:, 0] - F[1:, -1])
    assert np.abs(dV - expected).max() / np.abs(dV).max() < 1e-10


# convergence: Against a fine-grid solution the error falls at about second order.
def test_solver_converges_at_second_order():
    t = np.linspace(0, 0.05, 11)
    final = {N: B.run(0.5, pulse(0.05), t, ncyc=1, N=N, u_out_t=zero)[4][-1]
             for N in (50, 100, 200, 400)}
    err = {N: np.sqrt(np.mean((final[N] - final[400].reshape(N, -1).mean(axis=1)) ** 2))
           for N in (50, 100, 200)}
    assert np.log2(err[50] / err[100]) > 1.5 and np.log2(err[100] / err[200]) > 1.5


# smoke: A pulse through the 50% stenosis leaves the state finite and positive.
def test_solver_state_stays_physical_through_a_pulse():
    t = np.linspace(0, 0.05, 11)
    *_, A, Q, _ = B.run(0.5, pulse(0.05), t, ncyc=1, N=100, u_out_t=zero)
    assert np.isfinite(A).all() and np.isfinite(Q).all() and A.min() > 0


# unit: The stenosis halves the area at its centre, x = 30 mm, at severity 0.5.
def test_stenosis_geometry_hits_the_requested_severity():
    x = np.linspace(0, B.LEN, 201)
    ratio = B.geometry(x, 0.5)[0] / B.geometry(x, 0.0)[0]
    assert ratio.min() == pytest.approx(0.5, abs=1e-12)
    assert x[np.argmin(ratio)] == pytest.approx(0.030, abs=1e-12)


# unit: The Windkessel ghost state satisfies the relation it was solved from.
def test_windkessel_boundary_satisfies_its_relation():
    A0, beta = B.geometry(np.linspace(0, B.LEN, 50))
    Pc, R1 = 1000.0, 1e6
    *_, A_g, Q_g = B.ghost_windkessel(1.01 * A0, 1e-4 * np.ones(50), beta, A0, 0.2, Pc, R1)
    assert abs(beta[-1] * (np.sqrt(A_g) - np.sqrt(A0[-1])) - Pc - R1 * Q_g) < 1e-6


# coagulation (06)

def vessel(N=100, u=0.0):
    dx = B.LEN / N
    return dx, (np.arange(N) + 0.5) * dx, np.full(N, 1e-3), np.full(N + 1, 1e-3 * u)


# conservation: In a closed vessel fibrinogen plus fibrin is conserved.
def test_closed_vessel_conserves_fibrinogen_plus_fibrin():
    dx, x, A, Qf = vessel()
    H = 0.05 * np.exp(-((x - 0.03) / 0.005) ** 2)
    G, F = np.ones(100), np.zeros(100)
    total = lambda: (A * (G + F)).sum() * dx
    start = total()
    for _ in range(500):
        H, G, F = C.step(H, G, F, A, A, Qf, dx, 1e-3, 0.0, 5.0, None, 1.0)
    assert abs(total() - start) / start < 1e-8


# analytic: A well-mixed vessel follows G = exp(-2 kappa H t), F = 1 - G, with
# error falling at second order in the time step.
def test_well_mixed_reaction_matches_the_exact_solution_at_second_order():
    def error(dt, kappa=2.0, H0=0.5, t_end=0.5, N=20):
        A, Qf = np.full(N, 1e-3), np.zeros(N + 1)
        H, G, F = np.full(N, H0), np.ones(N), np.zeros(N)
        for _ in range(int(round(t_end / dt))):
            H, G, F = C.step(H, G, F, A, A, Qf, B.LEN / N, dt, 0.0, kappa, None, 1.0)
        return abs(G[0] - np.exp(-2 * kappa * H0 * t_end))
    e = [error(dt) for dt in (4e-3, 2e-3, 1e-3)]
    assert e[2] < 1e-6 and e[0] / e[1] > 3.6 and e[1] / e[2] > 3.6


# property: With flow and a wall source, concentrations stay non-negative and
# fibrin never decreases.
def test_species_non_negative_and_fibrin_monotone():
    dx, x, A, Qf = vessel(u=0.3)
    Swall = 5e-4 * np.exp(-((x - 0.03) / 0.005) ** 2)
    H, G, F = np.zeros(100), np.ones(100), np.zeros(100)
    dt = C.stable_dt(Qf, A, dx, 1e-6)
    for _ in range(1000):
        F_old = F
        H, G, F = C.step(H, G, F, A, A, Qf, dx, dt, 1e-6, 5.0, Swall, 1.0)
        assert (F >= F_old - 1e-15).all()
    assert min(H.min(), G.min(), F.min()) >= -1e-9


def drive_uniform(face_flux, N=100):
    """Advect a uniform C = 1 through a solver pulse, interval by interval."""
    t = np.linspace(0, 0.05, 11)
    _, _, _, tt, A, Q, F = B.run(0.5, pulse(0.05), t, ncyc=1, N=N, u_out_t=zero)
    dx, Cc = B.LEN / N, np.ones(N)
    for k in range(1, len(tt)):
        span, Qf = tt[k] - tt[k - 1], face_flux(F, Q, k)
        n = max(1, int(np.ceil(T.max_cfl(Qf, A[k - 1], dx, span) / 0.4)))
        for s in range(n):
            a0 = A[k - 1] + s / n * (A[k] - A[k - 1])
            a1 = A[k - 1] + (s + 1) / n * (A[k] - A[k - 1])
            Cc = T.step2(Cc, a0, a1, Qf, dx, span / n, None, 1.0, 1.0, 2)
    return np.abs(Cc - 1).max()


# consistency: Driven by the solver's face fluxes, a uniform concentration stays
# uniform to roundoff
def test_uniform_concentration_is_preserved_by_solver_fluxes():
    assert drive_uniform(lambda F, Q, k: F[k]) < 1e-12


# negative control: Driven by interpolated A and Q it is not, so the test above
# can actually fail.
def test_uniform_concentration_is_destroyed_by_interpolated_fluxes():
    interp = lambda F, Q, k: np.concatenate(([Q[k][0]], 0.5 * (Q[k][:-1] + Q[k][1:]), [Q[k][-1]]))
    assert drive_uniform(interp) > 1e-3


# stenosis PIGNN (07)

# consistency: The geometry the PIGNN is given matches the geometry the solver ran on.
@pytest.mark.parametrize("nnodes", [10, 40, 80])
def test_pignn_geometry_matches_solver_geometry(nnodes):
    p = S.geometry(nnodes, 0.5)
    A0, beta = B.geometry(p["x"], 0.5)
    assert np.abs(p["A0"].numpy().ravel() / A0 - 1).max() < 1e-12
    assert np.abs(p["beta"].numpy().ravel() / beta - 1).max() < 1e-12


# consistency: 07's copy of the graph Laplacian equals 04's at 10 nodes.
def test_laplacians_in_04_and_07_agree():
    L, _ = P.build_adjacency()
    assert (S.laplacian(P.nodes) - L).abs().max() < 1e-12


# :known defect: Every point of the node sweep (fig 6) should have a spread over
# at least two seeds.  The 10- and 20-node points are single runs.
@pytest.mark.xfail(strict=True, reason="nodes_r2sd is NaN at 10 and 20 nodes: one seed only")
def test_node_sweep_has_a_spread_at_every_node_count():
    data = np.load(ROOT / "figures" / "figure_data.npz")
    assert np.isfinite(data["nodes_r2sd"]).all()
