# PyTorch version of the single-artery PIGNN from Sen et al. (2024).
# Original code (TensorFlow + Spektral):
#   https://github.com/ahmetsenemse/PIGNN-1D-Blood-Flow-Simulation
#   PIGNN_1_artery/GNN.py and Utils/{Model,Physics,Gradient,Train_model}.py
#
# Same structure as pignn3_torch.py, minus the junction. Differences from the
# 3-artery case: one vessel (so no junction loss and no line-126 edges), 16
# channels instead of 32, and 30k epochs at lr 2e-3 dropping to 5e-4 at 15k.
#
# Velocity is measured at BOTH ends here, so only the area is really predicted.
#
# Two time schemes, chosen with setup(..., scheme=...):
#   "central"    Sen's own, (y[k+1] - y[k-1]) / 2dt. Skips level k, so a value
#                alternating between neighbouring steps has zero time
#                derivative and costs the loss nothing. This is what produces
#                the fine jitter in the predicted area, in his output too.
#   "trapezoid"  residual between neighbouring levels instead, with the spatial
#                terms averaged over the step (Crank-Nicolson). A zig-zag now
#                costs the loss something. Default.

import math
import time

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)  # original runs in float64


# ---------------------------------------------------------------- constants

nodes = 10

rho = 1060.0
mu = 0.0025
alpha = 1.33
p_ext = 9.986e3
Kr = -2.0 * alpha * mu * math.pi / rho / (alpha - 1)  # ~ -8*pi*mu/rho, not -22*pi as in the paper

t_start, t_end = 4.94, 5.76  # one cardiac cycle

# (length, taper slope, inlet radius) in metres -- same vessel as the 3-artery parent
vessel = (0.06, -0.0033667, 0.018206)


# ---------------------------------------------------------------- data

def load_history(path, point):
    """One history point from a .his file. Point 1 is the inlet, 4 the outlet;
    2 (x = 0.030, mid-vessel) and 3 (x = 0.040) are interior and unused by Sen,
    so they serve as held-out validation."""
    data = np.loadtxt(path)
    data = data[data[:, 6] == point]
    data = data[(data[:, 0] >= t_start) & (data[:, 0] <= t_end)][::2]
    return data[:, 3], data[:, 5]          # u, A


# x of each history point, read from the .his header
HISTORY_X = {1: 0.0, 2: 0.030, 3: 0.040, 4: 0.060}


def load_wave(path, outlet):
    # .his columns: t, P, Pe, U, Q, A, point
    # point 1 is the vessel inlet, the highest point number is the outlet
    data = np.loadtxt(path)
    if outlet:
        point = data[:, 6].max()
    else:
        point = 1
    data = data[data[:, 6] == point]
    data = data[(data[:, 0] >= t_start) & (data[:, 0] <= t_end)]
    data = data[::2]  # every second row -> 206 time steps
    u = data[:, 3:4]
    A = data[:, 5:6]
    t = data[:, 0:1]
    return u, A, t


def vessel_props(length, slope, r_in):
    x = np.linspace(0, length, nodes)
    R0 = slope * x + r_in
    A0 = 3.14 * R0**2
    Eh = 0.1 * (3e6 * np.exp(-900 * R0) + 489871.1841) * R0
    beta = (4 / 3) * 1.772 * (Eh / A0)

    # scales so the network sees O(1) numbers
    As = A0.min()                                        # area
    Ls = math.sqrt(As)                                   # length
    Us = math.sqrt(2 * Eh.max() / (3 * rho * R0.min()))  # velocity
    ps = rho * Us**2                                     # pressure

    return {
        "x": x,
        "dx": x[1] - x[0],
        "A0": torch.tensor(A0).reshape(nodes, 1),
        "beta": torch.tensor(beta).reshape(nodes, 1),
        "As": As, "Ls": Ls, "Us": Us, "ps": ps,
    }


# ---------------------------------------------------------------- graph

def build_adjacency():
    # one vessel: just a chain. The junction block in GNN.py never runs with a
    # single vessel, so the line-126 edges don't exist in this case.
    adj = np.zeros((nodes, nodes))
    for k in range(nodes - 1):
        adj[k, k + 1] = 1
        adj[k + 1, k] = 1

    # same as spektral normalized_laplacian(symmetric=True) + rescale_laplacian
    deg = adj.sum(axis=1)
    d = np.zeros(nodes)
    d[deg > 0] = deg[deg > 0] ** -0.5
    L = np.eye(nodes) - d[:, None] * adj * d[None, :]
    lmax = np.linalg.eigvalsh(L).max()
    L = 2.0 / lmax * L - np.eye(nodes)
    return torch.tensor(L), adj


# ---------------------------------------------------------------- model

class ARMALayer(nn.Module):
    # spektral ARMAConv with order=1, iterations=1:
    #   out = act(gcn_act(L @ x @ W + x @ V + b))
    def __init__(self, n_in, n_out, gcn_act, act):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_in, n_out))
        nn.init.xavier_uniform_(self.W)
        self.V = nn.Parameter(torch.empty(n_in, n_out))
        nn.init.xavier_uniform_(self.V)
        self.b = nn.Parameter(torch.zeros(n_out))
        self.gcn_act = gcn_act
        self.act = act

    def forward(self, x, L):
        h = L @ (x @ self.W) + x @ self.V + self.b
        return self.act(self.gcn_act(h))


class PIGNN(nn.Module):
    # 6 ARMA layers, 16 channels (the 3-artery case uses 32)
    # output per node: [u at Nt times | log A at Nt times]
    def __init__(self, n_in, n_out, hidden=16):
        super().__init__()
        leaky = nn.LeakyReLU(0.3)  # keras default slope, not pytorch's 0.01
        layers = [ARMALayer(n_in, hidden, leaky, torch.tanh)]
        for _ in range(4):
            layers.append(ARMALayer(hidden, hidden, leaky, torch.tanh))
        layers.append(ARMALayer(hidden, n_out, nn.Identity(), torch.tanh))
        self.layers = nn.ModuleList(layers)

    def forward(self, x, L):
        for layer in self.layers:
            x = layer(x, L)
        return x


def split_output(out, Nt):
    u = out[:, :Nt]
    A = torch.exp(out[:, Nt:])  # network outputs log A
    return u, A


# ---------------------------------------------------------------- physics

def d_dt_central(y, Ls, Us, dt):
    # Sen's scheme: central difference over k-1, k+1; wraps round at the ends
    h = dt * 2 / (Ls / Us)
    first = (y[:, 1:2] - y[:, -2:-1]) / h
    middle = (y[:, 2:] - y[:, :-2]) / h
    return torch.cat([first, middle, first], dim=1)


def step_residual(y, f, Ls, Us, dt):
    # (y[k+1] - y[k])/dt - (f[k] + f[k+1])/2, cyclic in k, so every pair of
    # neighbouring time levels is constrained
    h = dt / (Ls / Us)
    y_next = torch.roll(y, -1, dims=1)
    f_next = torch.roll(f, -1, dims=1)
    return (y_next - y) / h - 0.5 * (f + f_next)


def d_dx(y, Ls, dx):
    # central inside the vessel, one-sided at the two ends
    start = (y[1:2] - y[0:1]) / (dx / Ls)
    middle = (y[2:] - y[:-2]) / (2 * dx / Ls)
    end = (y[-1:] - y[-2:-1]) / (dx / Ls)
    return torch.cat([start, middle, end], dim=0)


def vessel_residuals(A, u, p, dt, scheme="trapezoid"):
    # non-dimensional mass and momentum residuals
    P = (p_ext + p["beta"] * (torch.sqrt(A * p["As"]) - torch.sqrt(p["A0"]))) / p["ps"]

    A_x = d_dx(A, p["Ls"], p["dx"])
    P_x = d_dx(P, p["Ls"], p["dx"])
    u_x = d_dx(u, p["Ls"], p["dx"])

    # A_t = f_A and u_t = f_u
    f_A = -(A * u_x + u * A_x)
    f_u = -(1.33 * u * u_x + P_x - (Kr / p["Us"] / p["Ls"]) * u / A)

    if scheme == "central":
        mass = d_dt_central(A, p["Ls"], p["Us"], dt) - f_A
        momentum = d_dt_central(u, p["Ls"], p["Us"], dt) - f_u
    elif scheme == "trapezoid":
        mass = step_residual(A, f_A, p["Ls"], p["Us"], dt)
        momentum = step_residual(u, f_u, p["Ls"], p["Us"], dt)
    else:
        raise ValueError(f"unknown scheme {scheme!r}")

    return (mass**2).mean() + (momentum**2).mean(), P


def r2(true, pred):
    return 1 - ((true - pred)**2).sum() / ((true - true.mean())**2).sum()


# ---------------------------------------------------------------- set-up

def setup(snaps_dir, scheme="trapezoid"):
    p = vessel_props(*vessel)

    u_in, A_in, t = load_wave(f"{snaps_dir}/sim_1_1.his", outlet=False)
    u_out, A_out, _ = load_wave(f"{snaps_dir}/sim_1_1.his", outlet=True)
    dt = float(t[1, 0] - t[0, 0])
    Nt = len(t)

    # node features: normalised A0, normalised beta, position along the vessel
    A0 = p["A0"].numpy().ravel()
    beta = p["beta"].numpy().ravel()
    x = np.zeros((nodes, 3))
    x[:, 0] = (A0 - A0.min()) / (A0.max() - A0.min())
    x[:, 1] = (beta - beta.min()) / (beta.max() - beta.min())
    x[:, 2] = p["dx"] * np.arange(nodes) / p["x"].max()

    # velocity "measured" at both ends of the vessel
    meas = {
        0: torch.tensor(u_in[:, 0] / p["Us"]),
        nodes - 1: torch.tensor(u_out[:, 0] / p["Us"]),
    }

    # reference data at both ends. The velocity here is the same data the loss
    # uses, so only the area curves are a real test.
    test_u = [torch.tensor(u_in[:, 0] / p["Us"]), torch.tensor(u_out[:, 0] / p["Us"])]
    test_A = [torch.tensor(A_in[:, 0] / p["As"]), torch.tensor(A_out[:, 0] / p["As"])]

    L, adj = build_adjacency()

    # all four history points, for validation. Point 3 lands exactly on node 6;
    # point 2 falls midway between nodes 4 and 5, so it is interpolated.
    interior = {}
    for pt, xh in HISTORY_X.items():
        u_h, A_h = load_history(f"{snaps_dir}/sim_1_1.his", pt)
        k = int(np.floor(xh / p["dx"] + 1e-9))
        k = min(k, nodes - 2)
        frac = (xh - p["x"][k]) / p["dx"]
        interior[pt] = {"x": xh, "node": k, "frac": frac, "u": u_h, "A": A_h}

    return {
        "props": p, "dt": dt, "Nt": Nt, "t": t, "scheme": scheme,
        "u_in": u_in, "A_in": A_in, "u_out": u_out, "A_out": A_out,
        "x": torch.tensor(x), "L": L, "adj": adj,
        "meas": meas, "test_u": test_u, "test_A": test_A,
        "interior": interior,
    }


# ---------------------------------------------------------------- training

def loss_fn(out, S):
    u, A = split_output(out, S["Nt"])
    p = S["props"]

    phys, _ = vessel_residuals(A, u, p, S["dt"], S["scheme"])

    meas = ((u[0] - S["meas"][0])**2).mean()
    meas = meas + ((u[-1] - S["meas"][nodes - 1])**2).mean()
    # single area value at the inlet
    meas = meas + ((A[0, 0] - p["A0"][0, 0] / p["As"] * 1.02)**2).mean()

    total = phys + meas
    return total, {"phys": phys.item(), "meas": meas.item()}


@torch.no_grad()
def metrics(model, S):
    # R2 of the area at both ends (the velocity there is used in the loss)
    u, A = split_output(model(S["x"], S["L"]), S["Nt"])
    r2_A = (r2(S["test_A"][0], A[0]) + r2(S["test_A"][1], A[-1])) / 2
    r2_u = (r2(S["test_u"][0], u[0]) + r2(S["test_u"][1], u[-1])) / 2
    return r2_A.item(), r2_u.item()


@torch.no_grad()
def history_metrics(model, S):
    """R2 at each history point, in physical units. Points 2 and 3 are interior
    and held out; velocity at 1 and 4 is what the loss is trained on."""
    u, A = predict(model, S)
    rows = {}
    for pt, h in S["interior"].items():
        k, frac = h["node"], h["frac"]
        pick = lambda Y: (1 - frac) * Y[k] + frac * Y[k + 1]
        rows[pt] = {"x": h["x"],
                    "u": r2(torch.tensor(h["u"]), torch.tensor(pick(u))).item(),
                    "A": r2(torch.tensor(h["A"]), torch.tensor(pick(A))).item()}
    return rows


def train(S, epochs=30_000, lr=2e-3, lr_drop_at=15_000, lr_drop=5e-4, seed=0, log_every=2500):
    torch.manual_seed(seed)
    model = PIGNN(S["x"].shape[1], 2 * S["Nt"])
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    t0 = time.time()
    for ep in range(epochs):
        if ep == lr_drop_at:
            for g in opt.param_groups:
                g["lr"] = lr_drop

        opt.zero_grad()
        loss, parts = loss_fn(model(S["x"], S["L"]), S)
        loss.backward()
        opt.step()
        history.append(loss.item())

        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            r2_A, r2_u = metrics(model, S)
            print(f"ep {ep:6d}  loss {loss.item():.3e}  phys {parts['phys']:.2e}  "
                  f"meas {parts['meas']:.2e}  R2 A {r2_A:.4f}  R2 u {r2_u:.4f}  "
                  f"({time.time() - t0:.0f}s)")
    return model, history


@torch.no_grad()
def predict(model, S):
    # dimensional u (m/s) and A (m^2), each (nodes, Nt)
    u, A = split_output(model(S["x"], S["L"]), S["Nt"])
    p = S["props"]
    return (u * p["Us"]).numpy(), (A * p["As"]).numpy()
