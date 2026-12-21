"""Train Sen's PIGNN on a stenosed vessel, sweeping the graph resolution.

The PIGNN assimilates measured velocity at both ends, so it cannot be pointed
at a vessel nobody has measured.  The measurements here come from the forward
solver in 06_forward_solver_stenosis instead, which lets the network be tested
on a geometry that has no experimental data.

Everything else follows the published setup: trapezoid time scheme, 30k epochs,
lr 2e-3 halving at 15k, 16 channels, 6 ARMA layers.  Only the node count and
the vessel geometry change.

Usage:  python run_node_sweep.py            # 10, 20, 40, 80 nodes, seed 0
        python run_node_sweep.py 40 0 1 2   # one node count, three seeds
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_sen_1artery_torch_port"))
import pignn1_torch as P

FLOW = Path(__file__).resolve().parents[1] / "06_forward_solver_stenosis"
SEVERITY, X_S, SIGMA = 0.5, 0.030, 0.005
HELD_OUT = (0.030, 0.040)          # in no loss term


def geometry(nnodes, severity):
    """Node A0 and beta, matching blood1d.geometry on the solver's grid."""
    length, slope, r_in = P.vessel
    x = np.linspace(0, length, nnodes)
    R_base = slope * x + r_in
    A0 = 3.14 * R_base**2 * (1.0 - severity * np.exp(-0.5 * ((x - X_S) / SIGMA)**2))
    R0 = np.sqrt(A0 / 3.14)
    Eh = 0.1 * (3e6 * np.exp(-900 * R0) + 489871.1841) * R0
    beta = (4 / 3) * 1.772 * (Eh / A0)
    As = A0.min()
    Us = math.sqrt(2 * Eh.max() / (3 * P.rho * R0.min()))
    return {"x": x, "dx": x[1] - x[0],
            "A0": torch.tensor(A0).reshape(nnodes, 1),
            "beta": torch.tensor(beta).reshape(nnodes, 1),
            "As": As, "Ls": math.sqrt(As), "Us": Us, "ps": P.rho * Us**2}


def laplacian(n):
    adj = np.zeros((n, n))
    for k in range(n - 1):
        adj[k, k + 1] = adj[k + 1, k] = 1
    deg = adj.sum(1)
    d = np.zeros(n)
    d[deg > 0] = deg[deg > 0] ** -0.5
    L = np.eye(n) - d[:, None] * adj * d[None, :]
    return torch.tensor(2.0 / np.linalg.eigvalsh(L).max() * L - np.eye(n))


def solver_field(tag):
    g = np.loadtxt(FLOW / f"{tag}.txt.geom")
    d = np.loadtxt(FLOW / f"{tag}.txt.field")
    n = len(g)
    return g[:, 0], d[:, 0], d[:, 1:1 + n], d[:, 1 + n:1 + 2 * n]


def at(xs, A, Q, xq):
    i = int(np.clip(np.searchsorted(xs, xq), 0, len(xs) - 1))
    return Q[:, i] / A[:, i], A[:, i]


def r2(true, pred):
    true, pred = np.asarray(true), np.asarray(pred)
    return 1 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum()


def train(tag, severity, nnodes, seed=0, epochs=30_000):
    p = geometry(nnodes, severity)
    xs, t, A, Q = solver_field(tag)
    u_in, A_in = at(xs, A, Q, 0.0)
    u_out, _ = at(xs, A, Q, P.vessel[0])

    a0, bt = p["A0"].numpy().ravel(), p["beta"].numpy().ravel()
    feat = np.zeros((nnodes, 3))
    feat[:, 0] = (a0 - a0.min()) / (a0.max() - a0.min())
    feat[:, 1] = (bt - bt.min()) / (bt.max() - bt.min())
    feat[:, 2] = p["dx"] * np.arange(nnodes) / p["x"].max()
    X, L = torch.tensor(feat), laplacian(nnodes)

    Nt, dt = len(t), float(t[1] - t[0])
    mi, mo = torch.tensor(u_in / p["Us"]), torch.tensor(u_out / p["Us"])
    anchor = float(A_in[0] / p["As"])     # from the solver, not the published 1.02

    keep = P.nodes
    P.nodes = nnodes
    torch.manual_seed(seed)
    model = P.PIGNN(3, 2 * Nt)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for ep in range(epochs):
        if ep == epochs // 2:
            for g in opt.param_groups:
                g["lr"] = 5e-4
        opt.zero_grad()
        u, Ah = P.split_output(model(X, L), Nt)
        phys, _ = P.vessel_residuals(Ah, u, p, dt, "trapezoid")
        meas = (((u[0] - mi) ** 2).mean() + ((u[-1] - mo) ** 2).mean()
                + ((Ah[0, 0] - anchor) ** 2).mean())
        (phys + meas).backward()
        opt.step()
    with torch.no_grad():
        u, Ah = P.split_output(model(X, L), Nt)
        un, An = u.numpy() * p["Us"], Ah.numpy() * p["As"]
        loss = float(phys + meas)
    P.nodes = keep

    scores = {}
    for xh in HELD_OUT:
        uh, Ahh = at(xs, A, Q, xh)
        k = min(int(np.floor(xh / p["dx"] + 1e-9)), nnodes - 2)
        f = (xh - p["x"][k]) / p["dx"]
        pick = lambda Y: (1 - f) * Y[k] + f * Y[k + 1]
        scores[xh] = (r2(uh, pick(un)), r2(Ahh, pick(An)))
    return scores, loss, p["dx"]


def main():
    args = [int(a) for a in sys.argv[1:]]
    counts = [args[0]] if args else [10, 20, 40, 80]
    seeds = args[1:] or [0]
    for n in counts:
        for s in seeds:
            sc, loss, dx = train("stenosed", SEVERITY, n, seed=s)
            mean_A = np.mean([sc[x][1] for x in HELD_OUT])
            print(f"n={n:3d} seed={s} dx={dx*1e3:5.2f}mm  loss {loss:.3e}  "
                  f"held-out R2 area {mean_A:7.4f}")


if __name__ == "__main__":
    main()
