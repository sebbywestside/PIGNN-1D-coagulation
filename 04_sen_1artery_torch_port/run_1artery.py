# Train the 1-artery PIGNN and compare against Sen's saved TensorFlow output.
# Run from this folder:  python3 run_1artery.py
# Takes about 70 s on a laptop CPU.

import numpy as np
import torch
import matplotlib.pyplot as plt

import pignn1_torch as P

SNAPS = "../03_sen_3artery_torch_port/sen_pignn/PIGNN_1_artery/Snaps"
SEN_OUT = "../03_sen_3artery_torch_port/sen_pignn/PIGNN_1_artery"

S = P.setup(SNAPS)
model, history = P.train(S, epochs=30_000, log_every=5000)
u, A = P.predict(model, S)

torch.save(model.state_dict(), "pignn1_30k.pt")
np.save("pignn1_u.npy", u)
np.save("pignn1_A.npy", A)

# Sen's own output, saved in his repo
A_tf = np.load(f"{SEN_OUT}/A.npy")
u_tf = np.load(f"{SEN_OUT}/V.npy")


def r2(true, pred):
    return 1 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum()


print("\nport vs Sen's TensorFlow output (all nodes, all times)")
for name, ours, theirs in [("A", A, A_tf), ("u", u, u_tf)]:
    diff = np.abs(ours - theirs)
    print(f"  {name}: mean abs diff {diff.mean():.3e} "
          f"({100 * diff.mean() / np.abs(theirs).mean():.2f}% of mean |ref|), "
          f"R2 {r2(theirs, ours):.5f}")

print("\nvs the 1-D solver at the vessel ends")
ref = {"A in": S["A_in"][:, 0], "A out": S["A_out"][:, 0],
       "u in": S["u_in"][:, 0], "u out": S["u_out"][:, 0]}
ours = {"A in": A[0], "A out": A[-1], "u in": u[0], "u out": u[-1]}
theirs = {"A in": A_tf[0], "A out": A_tf[-1], "u in": u_tf[0], "u out": u_tf[-1]}
print(f'  {"":8s} {"ours":>9s} {"Sen":>9s}')
for k in ref:
    print(f"  {k:8s} {r2(ref[k], ours[k]):9.5f} {r2(ref[k], theirs[k]):9.5f}")

# figure
t = S["t"][:, 0]
fig, ax = plt.subplots(2, 3, figsize=(15, 7))
for col, (title, k) in enumerate([("inlet (node 0)", 0), ("outlet (node 9)", -1)]):
    u_ref = S["u_in" if k == 0 else "u_out"][:, 0]
    A_ref = S["A_in" if k == 0 else "A_out"][:, 0]
    ax[0, col].plot(t, u_ref, "k-", lw=2, label="1-D solver")
    ax[0, col].plot(t, u_tf[k], "b-", lw=1, label="Sen (TensorFlow)")
    ax[0, col].plot(t, u[k], "r--", lw=1, label="this port")
    ax[0, col].set_title(title)
    ax[0, col].set_ylabel("u (m/s)")
    ax[0, col].legend(fontsize=8)
    ax[1, col].plot(t, A_ref * 1e6, "k-", lw=2)
    ax[1, col].plot(t, A_tf[k] * 1e6, "b-", lw=1)
    ax[1, col].plot(t, A[k] * 1e6, "r--", lw=1)
    ax[1, col].set_ylabel("A (mm$^2$)")
    ax[1, col].set_xlabel("t (s)")

ax[0, 2].semilogy(history)
ax[0, 2].set_title("training loss")
ax[0, 2].set_xlabel("epoch")

im = ax[1, 2].imshow((A - A_tf) * 1e6, aspect="auto", origin="lower", cmap="RdBu",
                     extent=[t[0], t[-1], 0, 9])
ax[1, 2].set_title("area: port $-$ Sen TF (mm$^2$)")
ax[1, 2].set_xlabel("t (s)")
ax[1, 2].set_ylabel("node")
plt.colorbar(im, ax=ax[1, 2])

plt.tight_layout()
plt.savefig("result_1artery.png", dpi=110)
print("\nsaved result_1artery.png")
