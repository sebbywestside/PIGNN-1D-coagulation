# %% [markdown]
# # 1-D heat transfer with a physics-informed graph neural network (PIGNN)
#
# Warm-up before extending Sen's PIGNN. Same setup as his 1-D blood flow model, applied to the 1-D heat equation:
#
# $$\frac{\partial T}{\partial t} = \kappa \frac{\partial^2 T}{\partial x^2}, \qquad x\in[0,1],\quad T(0,t)=T(1,t)=0,\quad T(x,0)=\sin(\pi x)$$
#
# Exact solution: $T(x,t) = e^{-\kappa\pi^2 t}\sin(\pi x)$.
#
# Steps:
# 1. Build the graph (nodes along the rod, edges between neighbours).
# 2. A small message-passing GNN. Each node outputs its whole time history (time is an *output dimension*, as in Sen).
# 3. Physics loss = discretised PDE residual + boundary + initial conditions. **No solution data is used.**
# 4. Compare with the exact solution.
# 5. Add advection ($u\,\partial T/\partial x$), the shape of Masri's transport equation with $\alpha = 1$.
# 6. Train window by window ("train 1 cycle -> output -> retrain") and watch the error build up.
#
# CPU, roughly 1 min per training run.

# %%
import math, time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

# %% [markdown]
# ## 1. Problem set-up and the graph
#
# - `N` nodes evenly spaced on $[0,1]$ (spacing `dx`).
# - Each window is `Nt` time steps of length `dt`, so it covers `tau = Nt*dt`.
# - Edges connect each node to its left and right neighbour, in both directions. A vessel network would just add more edges at the junctions; nothing else in the code changes.

# %%
kappa = 0.1          # diffusivity
N     = 21           # graph nodes along the rod
Nt    = 40           # time steps the network outputs per window
tau   = 1.0          # length of one time window
dx    = 1.0 / (N - 1)
dt    = tau / Nt

x = torch.linspace(0, 1, N, device=device)            # node positions
t = torch.linspace(0, tau, Nt + 1, device=device)     # time levels 0..Nt

# edge_index[0] = source node j, edge_index[1] = target node i  (message j -> i)
src = torch.cat([torch.arange(0, N-1), torch.arange(1, N)])
dst = torch.cat([torch.arange(1, N),   torch.arange(0, N-1)])
edge_index = torch.stack([src, dst]).to(device)
print("nodes:", N, " directed edges:", edge_index.shape[1])

def exact(x, t, kappa=kappa):
    # T(x,t) for every node (rows) and time level (columns)
    return torch.exp(-kappa * math.pi**2 * t)[None, :] * torch.sin(math.pi * x)[:, None]

# %% [markdown]
# ## 2. The GNN
#
# One message-passing layer:
# 1. For each edge $j\to i$, an MLP makes a message from $(h_i,\ h_j,\ x_j - x_i)$. The relative position tells it left from right.
# 2. Messages arriving at node $i$ are summed.
# 3. Another MLP updates $h_i$ from (old $h_i$, summed messages). This is a residual update.
#
# L layers let information travel L nodes. Diffusion over one window spreads about $\sqrt{\kappa\tau}\approx0.3$, i.e. ~6 nodes, so 8 layers is enough.
#
# Inputs per node: position $x_i$ and the initial temperature $T_0(x_i)$.
# Output per node: $T$ at the `Nt` future time levels.
#
# Feeding $T_0$ in as an input is what allows chaining: the end of window 1 becomes the input of window 2.

# %%
class MPLayer(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2*h + 1, h), nn.Tanh(), nn.Linear(h, h))
        self.upd = nn.Sequential(nn.Linear(2*h, h), nn.Tanh(), nn.Linear(h, h))

    def forward(self, hnode, pos, edge_index):
        j, i = edge_index                                  # source, target
        rel = (pos[j] - pos[i])[:, None] / dx              # +1 = right neighbour, -1 = left
        m = self.msg(torch.cat([hnode[i], hnode[j], rel], dim=1))
        agg = torch.zeros_like(hnode).index_add_(0, i, m)  # sum messages into each node
        return hnode + self.upd(torch.cat([hnode, agg], dim=1))

class PIGNN(nn.Module):
    def __init__(self, h=64, layers=8, nt=Nt):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(2, h), nn.Tanh(), nn.Linear(h, h))
        self.layers = nn.ModuleList([MPLayer(h) for _ in range(layers)])
        self.dec = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, nt))

    def forward(self, pos, T0, edge_index):
        hnode = self.enc(torch.stack([pos, T0], dim=1))
        for layer in self.layers:
            hnode = layer(hnode, pos, edge_index)
        Tfuture = self.dec(hnode)                          # (N, Nt): levels 1..Nt
        # hard-impose the initial condition: column 0 is exactly T0
        return torch.cat([T0[:, None], T0[:, None] + Tfuture], dim=1)   # (N, Nt+1)

model = PIGNN().to(device)
print("parameters:", sum(p.numel() for p in model.parameters()))

# %% [markdown]
# ## 3. The physics loss
#
# Like Sen, time is an output dimension, so derivatives are finite differences on the outputs, not autograd:
#
# - Space, using the graph: $\partial^2T/\partial x^2 \approx (T_{i-1} - 2T_i + T_{i+1})/\Delta x^2$, built from the edges.
# - Time, using Crank-Nicolson (average of the old and new levels):
#
# $$r_i^k = \frac{T_i^{k+1}-T_i^k}{\Delta t} - \frac{\kappa}{2}\left(\partial_{xx}T_i^{k+1} + \partial_{xx}T_i^{k}\right) \approx 0$$
#
# Total loss $= \text{mean}(r^2) + \lambda_{bc}\,\text{mean}(T_{\text{ends}}^2)$. The initial condition is already exact (it's hard-imposed in the model), so it needs no loss term.
#
# The `u` argument adds advection $u\,\partial T/\partial x$; it stays 0 until section 5.

# %%
def graph_laplacian(T, edge_index):
    # sum over neighbours of (T_j - T_i) / dx^2  ->  T_xx at interior nodes
    j, i = edge_index
    return torch.zeros_like(T).index_add_(0, i, T[j] - T[i]) / dx**2

def graph_upwind_dx(T, u):
    # dT/dx using the upstream neighbour (stable for advection)
    d = torch.zeros_like(T)
    if u >= 0: d[1:] = (T[1:] - T[:-1]) / dx
    else:      d[:-1] = (T[1:] - T[:-1]) / dx
    return d

def physics_loss(T, edge_index, kappa=kappa, u=0.0, lam_bc=10.0):
    rhs = kappa * graph_laplacian(T, edge_index)
    if u != 0.0:
        rhs = rhs - u * graph_upwind_dx(T, u)
    resid = (T[:, 1:] - T[:, :-1]) / dt - 0.5 * (rhs[:, 1:] + rhs[:, :-1])
    pde = (resid[1:-1] ** 2).mean()              # interior nodes only
    bc  = (T[[0, -1], 1:] ** 2).mean()           # T = 0 at both ends
    return pde + lam_bc * bc, pde.item(), bc.item()

# %% [markdown]
# ## 4. Train on window 1 and compare with the exact solution
#
# No solution data; the network learns from the physics residual alone. Adam, then L-BFGS to polish.

# %%
def train(model, T0, kappa=kappa, u=0.0, adam_steps=3000, lbfgs_steps=300, verbose=True):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1000, gamma=0.5)
    hist = []
    for it in range(adam_steps):
        opt.zero_grad()
        loss, pde, bc = physics_loss(model(x, T0, edge_index), edge_index, kappa, u)
        loss.backward(); opt.step(); sched.step()
        hist.append(loss.item())
        if verbose and it % 500 == 0:
            print(f"adam {it:5d}  loss {loss.item():.2e}  pde {pde:.2e}  bc {bc:.2e}")
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=lbfgs_steps,
                              line_search_fn="strong_wolfe")
    def closure():
        lbfgs.zero_grad()
        loss, _, _ = physics_loss(model(x, T0, edge_index), edge_index, kappa, u)
        loss.backward(); return loss
    lbfgs.step(closure)
    final = physics_loss(model(x, T0, edge_index), edge_index, kappa, u)[0].item()
    hist.append(final)
    if verbose: print(f"after L-BFGS   loss {final:.2e}")
    return hist

T0 = torch.sin(math.pi * x)
t0 = time.time()
hist = train(model, T0)
print(f"trained in {time.time()-t0:.0f}s")

# %%
with torch.no_grad():
    T_pred = model(x, T0, edge_index).cpu()
T_true = exact(x, t).cpu()
rel_err = (T_pred - T_true).norm() / T_true.norm()
print(f"relative L2 error vs exact: {rel_err:.2%}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].semilogy(hist); ax[0].set_title("training loss"); ax[0].set_xlabel("iteration")
for k in [0, Nt//4, Nt//2, Nt]:
    ax[1].plot(x.cpu(), T_true[:, k], "k-", lw=1)
    ax[1].plot(x.cpu(), T_pred[:, k], "o", ms=4, label=f"t={t[k].item():.2f}")
ax[1].set_title("profiles: lines = exact, dots = PIGNN"); ax[1].set_xlabel("x"); ax[1].legend()
im = ax[2].imshow((T_pred - T_true).T, aspect="auto", origin="lower",
                  extent=[0, 1, 0, tau], cmap="RdBu")
ax[2].set_title("error (PIGNN - exact)"); ax[2].set_xlabel("x"); ax[2].set_ylabel("t")
plt.colorbar(im, ax=ax[2]); plt.tight_layout(); plt.show()

# %% [markdown]
# Notes:
# - The error has two parts. One is how well the network minimises the residual. The other is the finite-difference scheme itself (dx = 0.05, dt = 0.025). Even a perfect optimiser only reproduces the discrete solution, which is the same caveat as for Sen's PIGNN.
# - Try `N = 41` or `Nt = 80` and see which part of the error shrinks.

# %% [markdown]
# ## 5. Add advection: the shape of the transport equation
#
# $$\frac{\partial T}{\partial t} + u\frac{\partial T}{\partial x} = \kappa\frac{\partial^2 T}{\partial x^2}$$
#
# This is Masri's averaged transport with a flat profile ($\alpha=1$), with a constant velocity $u$ and an added diffusion term. The ratio $u L/\kappa$ is the **Péclet number**:
# - small Pe: diffusion dominates;
# - large Pe: advection dominates, sharp fronts form, hard for PINNs (Krishnapriyan et al. 2021).
#
# Proteins in blood sit at very large Pe. Run Pe = 2 then Pe = 50 and compare. There's no simple exact solution here, so the check is a conventional finite-difference solver (the same scheme, solved directly). This is the role Masri's DG solver plays in the real project.

# %%
def fd_reference(T0, kappa, u, steps=Nt):
    # Crank-Nicolson with the same stencils, solved as a linear system each step
    n = N
    L = torch.zeros(n, n)
    for i in range(1, n-1):
        L[i, i-1] += kappa/dx**2; L[i, i] -= 2*kappa/dx**2; L[i, i+1] += kappa/dx**2
        if u >= 0: L[i, i] -= u/dx; L[i, i-1] += u/dx
        else:      L[i, i] += u/dx; L[i, i+1] -= u/dx
    I = torch.eye(n)
    A, B = I - 0.5*dt*L, I + 0.5*dt*L
    A[0], A[-1] = I[0], I[-1]; B[0], B[-1] = 0*I[0], 0*I[-1]   # T = 0 at both ends
    out = [T0.cpu()]
    for _ in range(steps):
        out.append(torch.linalg.solve(A, B @ out[-1]))
    return torch.stack(out, dim=1)

def run_advection(u, kappa=kappa):
    torch.manual_seed(0)
    m = PIGNN().to(device)
    T0 = torch.sin(math.pi * x)
    train(m, T0, kappa=kappa, u=u, verbose=False)
    with torch.no_grad():
        Tp = m(x, T0, edge_index).cpu()
    Tr = fd_reference(T0, kappa, u)
    err = (Tp - Tr).norm() / Tr.norm()
    return Tp, Tr, err

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, (u, kap) in zip(ax, [(0.2, 0.1), (0.5, 0.01)]):
    Tp, Tr, err = run_advection(u, kap)
    for k in [0, Nt//2, Nt]:
        a.plot(x.cpu(), Tr[:, k], "k-", lw=1)
        a.plot(x.cpu(), Tp[:, k], "o", ms=4, label=f"t={t[k].item():.2f}")
    a.set_title(f"u={u}, kappa={kap}, Pe={u/kap:.0f}  ->  error {err:.1%}")
    a.set_xlabel("x"); a.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. Window by window: "train 1 cycle -> output -> retrain"
#
# A window stands in for one cardiac cycle.
#
# 1. Train on window 1 starting from $T_0$.
# 2. Take the predicted final temperature $T(x,\tau)$ and make it the initial condition for window 2.
# 3. Warm start: keep the weights from window 1 and retrain briefly. Each window after the first is cheaper.
# 4. Repeat, and compare every window with the exact solution.
#
# The question is how the error behaves over many windows, since clotting needs many cycles.

# %%
n_windows = 5
torch.manual_seed(0)
m = PIGNN().to(device)
T_start = torch.sin(math.pi * x)
errors, finals = [], []
for w in range(n_windows):
    steps = 3000 if w == 0 else 800          # warm start: later windows train less
    train(m, T_start, adam_steps=steps, lbfgs_steps=200, verbose=False)
    with torch.no_grad():
        Tw = m(x, T_start, edge_index)
    t_global = t + w * tau
    Te = exact(x, t_global)
    errors.append(((Tw - Te).norm() / Te.norm()).item())
    finals.append((w, Tw[:, -1].cpu(), Te[:, -1].cpu()))
    print(f"window {w+1}: t in [{w*tau:.0f}, {(w+1)*tau:.0f}]  relative error {errors[-1]:.2%}")
    T_start = Tw[:, -1].detach()             # hand the final state to the next window

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(range(1, n_windows+1), errors, "o-"); ax[0].set_xlabel("window")
ax[0].set_ylabel("relative error"); ax[0].set_title("error vs window")
for w, Tp, Te in finals:
    ax[1].plot(x.cpu(), Te, "k-", lw=1); ax[1].plot(x.cpu(), Tp, "o", ms=4, label=f"end of window {w+1}")
ax[1].set_title("end-of-window profiles (lines = exact)"); ax[1].legend(); ax[1].set_xlabel("x")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7. To try
#
# 1. Graph vs plain MLP. Replace the GNN with an MLP on $(x,t)$ and autograd derivatives (a standard PINN). Compare accuracy and training time; Sen reports ~25-75x faster training for the PIGNN.
# 2. Higher Peclet. Push section 5 to Pe = 500. Where does it break? Try causal weighting (Wang et al.): weight the residual at time level $k$ by $\exp(-\epsilon\sum_{j<k} r_j^2)$.
# 3. Reaction term. Add a second field $F$ (stand-in for fibrin) with $\partial F/\partial t = k\,T$ at each node (no transport, just an ODE), and output both fields. That's the structure Melidoro's chemistry will need.
# 4. Gel endpoint. Record the first time $F$ passes a threshold at each node. Is the PIGNN's gel time more or less accurate than the field itself?
# 5. Junction. Add a third branch at the middle node (a "Y" graph). Needs a flux-conservation loss, as in Sen's interface loss and Masri 2022's mixing rule.
#
# Open questions
# - Is window-by-window retraining acceptable, or should time become a network input?
# - What output should the coagulation model target: the full fibrin field or the gelation time and place?
# - Does the per-window error build-up seen here matter over the many cycles a clot needs?
