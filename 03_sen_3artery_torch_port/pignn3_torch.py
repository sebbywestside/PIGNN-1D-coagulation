# PyTorch version of the 3-artery PIGNN from Sen et al. (2024).
# Original code (TensorFlow + Spektral):
#   https://github.com/ahmetsenemse/PIGNN-1D-Blood-Flow-Simulation
#   PIGNN_3_artery/GNN.py and Utils/{Model,Physics,Gradient,Train_model}.py
#
# outlet_edges=True keeps the extra edges from GNN.py line 126 (9-19, 9-29, 19-29).
# Setting it to False gives the graph without them (made no real difference, 1 Dec).

import math
import time

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)  # original runs in float64


# ---------------------------------------------------------------- constants

# vessel i goes from junction inlet_points[i] to outlet_points[i]
inlet_points = [0, 1, 1]
outlet_points = [1, 2, 2]
n_vessels = 3
nodes = 10  # nodes per vessel

rho = 1060.0
mu = 0.0025
alpha = 1.33
p_ext = 9.986e3
Kr = -2.0 * alpha * mu * math.pi / rho / (alpha - 1)  # ~ -8*pi*mu/rho, not -22*pi as in the paper

t_start, t_end = 4.94, 5.76  # one cardiac cycle

# (length, taper slope, inlet radius) in metres
vessels = [
    (0.06, -0.0033667, 0.018206),  # parent
    (0.02, 0.0, 0.015799),         # daughter 1
    (0.034, 0.0, 0.008561),        # daughter 2
]


# ---------------------------------------------------------------- data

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

    # each vessel gets its own scales so the network sees O(1) numbers
    As = A0.min()                                   # area
    Ls = math.sqrt(As)                              # length
    Us = math.sqrt(2 * Eh.max() / (3 * rho * R0.min()))  # velocity
    ps = rho * Us**2                                # pressure

    return {
        "x": x,
        "dx": x[1] - x[0],
        "A0": torch.tensor(A0).reshape(nodes, 1),
        "beta": torch.tensor(beta).reshape(nodes, 1),
        "As": As, "Ls": Ls, "Us": Us, "ps": ps,
    }


# ---------------------------------------------------------------- graph

def build_adjacency(outlet_edges=True):
    n = nodes * n_vessels
    adj = np.zeros((n, n))

    # chain along each vessel
    for v in range(n_vessels):
        for k in range(nodes - 1):
            a = v * nodes + k
            adj[a, a + 1] = 1
            adj[a + 1, a] = 1

    first = [v * nodes for v in range(n_vessels)]
    last = [v * nodes + nodes - 1 for v in range(n_vessels)]

    # junctions
    for i in range(n_vessels):
        for j in range(n_vessels):
            if i == j:
                continue
            if outlet_points[i] == inlet_points[j]:      # parent end - daughter start
                adj[last[i], first[j]] = 1
                adj[first[j], last[i]] = 1
            elif inlet_points[i] == inlet_points[j]:     # daughter start - daughter start
                adj[first[i], first[j]] = 1
                adj[first[j], first[i]] = 1
            elif outlet_points[i] == outlet_points[j]:
                adj[last[i], last[j]] = 1
            if outlet_edges:                             # GNN.py line 126, runs for every pair
                adj[last[j], last[i]] = 1

    # same as spektral normalized_laplacian(symmetric=True) + rescale_laplacian
    deg = adj.sum(axis=1)
    d = np.zeros(n)
    d[deg > 0] = deg[deg > 0] ** -0.5
    L = np.eye(n) - d[:, None] * adj * d[None, :]
    lmax = np.linalg.eigvalsh(L).max()
    L = 2.0 / lmax * L - np.eye(n)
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
    # 6 ARMA layers, 32 channels
    # output per node: [u at Nt times | log A at Nt times]
    def __init__(self, n_in, n_out, hidden=32):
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
    u, A = [], []
    for v in range(n_vessels):
        rows = out[v * nodes:(v + 1) * nodes]
        u.append(rows[:, :Nt])
        A.append(torch.exp(rows[:, Nt:]))  # network outputs log A
    return u, A


# ---------------------------------------------------------------- physics

def d_dt(y, Ls, Us, dt):
    # central difference in time; wraps round at the ends (periodic cycle)
    h = dt * 2 / (Ls / Us)
    first = (y[:, 1:2] - y[:, -2:-1]) / h
    middle = (y[:, 2:] - y[:, :-2]) / h
    return torch.cat([first, middle, first], dim=1)


def d_dx(y, Ls, dx):
    # central inside the vessel, one-sided at the two ends
    start = (y[1:2] - y[0:1]) / (dx / Ls)
    middle = (y[2:] - y[:-2]) / (2 * dx / Ls)
    end = (y[-1:] - y[-2:-1]) / (dx / Ls)
    return torch.cat([start, middle, end], dim=0)


def vessel_residuals(A, u, p, dt):
    # non-dimensional mass and momentum residuals for one vessel
    P = (p_ext + p["beta"] * (torch.sqrt(A * p["As"]) - torch.sqrt(p["A0"]))) / p["ps"]

    A_t = d_dt(A, p["Ls"], p["Us"], dt)
    u_t = d_dt(u, p["Ls"], p["Us"], dt)
    A_x = d_dx(A, p["Ls"], p["dx"])
    P_x = d_dx(P, p["Ls"], p["dx"])
    u_x = d_dx(u, p["Ls"], p["dx"])

    mass = A_t + A * u_x + u * A_x
    momentum = u_t + 1.33 * u * u_x + P_x - (Kr / p["Us"] / p["Ls"]) * u / A
    return (mass**2).mean() + (momentum**2).mean(), P


def junction_loss(P, u, A, props):
    # parent end -> both daughter starts:
    # total pressure continuous, flow conserved (all in dimensional units, then rescaled)
    s0, s1, s2 = props
    P0, u0, A0 = P[0][-1], u[0][-1], A[0][-1]
    P1, u1, A1 = P[1][0], u[1][0], A[1][0]
    P2, u2, A2 = P[2][0], u[2][0], A[2][0]

    tot0 = P0 * s0["ps"] + 0.5 * rho * (u0 * s0["Us"])**2
    tot1 = P1 * s1["ps"] + 0.5 * rho * (u1 * s1["Us"])**2
    tot2 = P2 * s2["ps"] + 0.5 * rho * (u2 * s2["Us"])**2

    q0 = u0 * s0["Us"] * A0 * s0["As"]
    q1 = u1 * s1["Us"] * A1 * s1["As"]
    q2 = u2 * s2["Us"] * A2 * s2["As"]

    l1 = (((tot0 - tot1) / s0["ps"])**2).mean()
    l2 = (((tot0 - tot2) / s0["ps"])**2).mean()
    l3 = (((q0 - q1 - q2) / s0["As"] / s0["Us"])**2).mean()
    return l1 + l2 + l3


def r2(true, pred):
    return 1 - ((true - pred)**2).sum() / ((true - true.mean())**2).sum()


# ---------------------------------------------------------------- set-up

def setup(snaps_dir, outlet_edges=True):
    props = [vessel_props(*v) for v in vessels]

    waves = []
    for v in range(n_vessels):
        f = f"{snaps_dir}/sim_1_{v + 1}.his"
        u_in, A_in, t = load_wave(f, outlet=False)
        u_out, A_out, _ = load_wave(f, outlet=True)
        waves.append({"u_in": u_in, "A_in": A_in, "u_out": u_out, "A_out": A_out})
    dt = float(t[1, 0] - t[0, 0])
    Nt = len(t)

    # node features: normalised A0, normalised beta, position along the vessel
    all_A0 = np.concatenate([p["A0"].numpy().ravel() for p in props])
    all_beta = np.concatenate([p["beta"].numpy().ravel() for p in props])
    x_max = max(p["x"].max() for p in props)

    x = np.zeros((nodes * n_vessels, 3))
    for v, p in enumerate(props):
        rows = slice(v * nodes, (v + 1) * nodes)
        x[rows, 0] = (p["A0"].numpy().ravel() - all_A0.min()) / (all_A0.max() - all_A0.min())
        x[rows, 1] = (p["beta"].numpy().ravel() - all_beta.min()) / (all_beta.max() - all_beta.min())
        x[rows, 2] = p["dx"] * np.arange(nodes) / x_max

    # velocity "measured" at the parent inlet and the two daughter outlets
    meas = {
        0: waves[0]["u_in"][:, 0] / props[0]["Us"],
        2 * nodes - 1: waves[1]["u_out"][:, 0] / props[1]["Us"],
        3 * nodes - 1: waves[2]["u_out"][:, 0] / props[2]["Us"],
    }

    # test data at the bifurcation, never used in training
    test_u = [waves[0]["u_out"] / props[0]["Us"],
              waves[1]["u_in"] / props[1]["Us"],
              waves[2]["u_in"] / props[2]["Us"]]
    test_A = [waves[0]["A_out"] / props[0]["As"],
              waves[1]["A_in"] / props[1]["As"],
              waves[2]["A_in"] / props[2]["As"]]

    L, adj = build_adjacency(outlet_edges)

    return {
        "props": props, "waves": waves, "dt": dt, "Nt": Nt, "t": t,
        "x": torch.tensor(x), "L": L, "adj": adj,
        "meas": {k: torch.tensor(m) for k, m in meas.items()},
        "test_u": [torch.tensor(a[:, 0]) for a in test_u],
        "test_A": [torch.tensor(a[:, 0]) for a in test_A],
    }


# ---------------------------------------------------------------- training

def loss_fn(out, S):
    u, A = split_output(out, S["Nt"])
    props = S["props"]

    phys = 0
    P = []
    for v in range(n_vessels):
        r, Pv = vessel_residuals(A[v], u[v], props[v], S["dt"])
        phys = phys + r
        P.append(Pv)

    meas = ((u[0][0] - S["meas"][0])**2).mean()
    meas = meas + ((u[1][-1] - S["meas"][2 * nodes - 1])**2).mean()
    meas = meas + ((u[2][-1] - S["meas"][3 * nodes - 1])**2).mean()
    # single area value at the parent inlet
    meas = meas + (A[0][0, 0] - props[0]["A0"][0, 0] / props[0]["As"] * 1.02)**2

    junc = junction_loss(P, u, A, props)

    total = phys + meas + junc
    return total, {"phys": phys.item(), "meas": meas.item(), "junc": junc.item()}


@torch.no_grad()
def metrics(model, S):
    # R2 at the bifurcation: parent end, daughter starts
    u, A = split_output(model(S["x"], S["L"]), S["Nt"])
    u_bif = [u[0][-1], u[1][0], u[2][0]]
    A_bif = [A[0][-1], A[1][0], A[2][0]]
    r2_A = sum(r2(S["test_A"][v], A_bif[v]) for v in range(n_vessels)) / n_vessels
    r2_u = sum(r2(S["test_u"][v], u_bif[v]) for v in range(n_vessels)) / n_vessels
    return r2_A.item(), r2_u.item()


def train(S, epochs=100_000, lr=1e-3, lr_drop_at=90_000, lr_drop=1e-4, seed=0, log_every=5000):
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
                  f"meas {parts['meas']:.2e}  junc {parts['junc']:.2e}  "
                  f"R2 A {r2_A:.3f}  R2 u {r2_u:.3f}  ({time.time() - t0:.0f}s)")
    return model, history


@torch.no_grad()
def predict(model, S):
    # dimensional u (m/s) and A (m^2), one (nodes, Nt) array per vessel
    u, A = split_output(model(S["x"], S["L"]), S["Nt"])
    props = S["props"]
    u_out = [(u[v] * props[v]["Us"]).numpy() for v in range(n_vessels)]
    A_out = [(A[v] * props[v]["As"]).numpy() for v in range(n_vessels)]
    return u_out, A_out
