"""Write wave.txt: time, inlet velocity, outlet velocity, from Sen's .his file.

Columns of a .his row: t, P, Pe, U, Q, A, point.  Point 1 is the vessel inlet
and the highest point number the outlet.  One cardiac cycle is taken, and
every second row kept, matching the sampling the PIGNN port uses.
"""
from pathlib import Path
import numpy as np

HIS = Path(__file__).resolve().parents[1] / (
    "03_sen_3artery_torch_port/sen_pignn/PIGNN_1_artery/Snaps/sim_1_1.his")
T0, T1 = 4.94, 5.76


def point(data, n):
    s = data[data[:, 6] == n]
    s = s[(s[:, 0] >= T0) & (s[:, 0] <= T1)][::2]
    return s[:, 0], s[:, 3]


def main():
    data = np.loadtxt(HIS)
    t, u_in = point(data, 1)
    _, u_out = point(data, data[:, 6].max())
    np.savetxt("wave.txt", np.column_stack([t, u_in, u_out]))
    print(f"wave.txt: {len(t)} rows, t {t[0]:.3f} to {t[-1]:.3f} s")


if __name__ == "__main__":
    main()
