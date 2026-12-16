# Compare Sen's central time derivative against the trapezoid scheme.
# Both schemes, 3 seeds each, 30k epochs: about 8 min on a laptop CPU.
#   python3 run_dt_comparison.py

import numpy as np

import pignn1_torch as P

SNAPS = "../03_sen_3artery_torch_port/sen_pignn/PIGNN_1_artery/Snaps"
SEEDS = [0, 1, 2]


def r2(true, pred):
    return 1 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum()


def jitter(y):
    # size of the step-to-step alternating component, relative to the mean.
    # The central scheme cannot see this, so it is free to leave it in.
    zigzag = y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]
    return np.abs(zigzag).mean() / np.abs(y).mean()


S0 = P.setup(SNAPS)
A_in, A_out = S0["A_in"][:, 0], S0["A_out"][:, 0]

print(f'{"scheme":12s} {"seed":>4s} {"R2 A in":>9s} {"R2 A out":>9s} {"jitter":>10s}')
results = {}
for scheme in ["central", "trapezoid"]:
    rows = []
    for seed in SEEDS:
        S = P.setup(SNAPS, scheme=scheme)
        model, _ = P.train(S, epochs=30_000, seed=seed, log_every=0)
        u, A = P.predict(model, S)
        rows.append((r2(A_in, A[0]), r2(A_out, A[-1]), jitter(A)))
        print(f"{scheme:12s} {seed:4d} {rows[-1][0]:9.5f} {rows[-1][1]:9.5f} {rows[-1][2]:10.2e}")
    results[scheme] = np.array(rows)

print()
print("mean over seeds")
for scheme, r in results.items():
    m, s = r.mean(axis=0), r.std(axis=0)
    print(f"{scheme:12s} R2 A in {m[0]:.5f}+-{s[0]:.5f}  "
          f"out {m[1]:.5f}+-{s[1]:.5f}  jitter {m[2]:.2e}+-{s[2]:.1e}")

# reference levels
A_ref = np.stack([A_in, A_out])
A_tf = np.load("../03_sen_3artery_torch_port/sen_pignn/PIGNN_1_artery/A.npy")
print(f"\n1-D solver jitter   {jitter(A_ref):.2e}")
print(f"Sen TF jitter       {jitter(A_tf):.2e}  (R2 {r2(A_in, A_tf[0]):.5f} / {r2(A_out, A_tf[-1]):.5f})")
