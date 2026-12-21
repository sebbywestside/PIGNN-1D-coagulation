"""Regenerate every figure for the 1-D PIGNN workstream.

Reads `figure_data.npz`, which holds exactly the series each figure plots, and
writes six PNGs beside it.  The heavy experiments are not rerun: the solver
fields, the training runs and the sweeps all land in that bundle first, written
by the scripts named under each figure below.

    python make_figures.py              # all six
    python make_figures.py 1 5          # only those

Figures
    1  time_scheme          the published central difference against the
                            corrected trapezoid residual (04_sen_1artery)
    2  volume_drift         why a forward run needs a Windkessel outlet
                            (06_forward_solver_stenosis, blood1d.py)
    3  haemodynamics        healthy against stenosed flow (blood1d.py)
    4  coagulation          three-species chemistry on each flow (coag1d.py)
    5  lesion_resolution    what governs PIGNN accuracy on a stenosis
                            (07_pignn_stenosis, run_node_sweep.py)
    6  node_sweep           accuracy and loss against node count (same)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "figure_data.npz"

HEALTHY = "#5A7D8C"      # cool, the reference case
STENOSED = "#C2362F"     # focal, the case under test
MUTED = "#9AA7A2"
BODY = "#44525C"


def style():
    plt.rcParams.update({
        "figure.dpi": 400, "savefig.dpi": 400, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "axes.titlepad": 8, "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.solid_capstyle": "round", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def letter(ax, ch):
    ax.text(-0.18, 1.02, ch, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    path = HERE / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.name}")


# ---------------------------------------------------------------- figure 1

def fig_time_scheme(d):
    """The published residual cannot see a zig-zag; the corrected one can."""
    t = d["stencil_t"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.6))

    for ax in (a, b):
        ax.plot(t, d["stencil_ref"] * 1e6, color="#333333", lw=2.4,
                alpha=0.25, label="Nektar1D", zorder=1)
        ax.plot(t, d["stencil_cen"] * 1e6, color=STENOSED, lw=1.1,
                label="published", zorder=3)
        ax.plot(t, d["stencil_tra"] * 1e6, color=HEALTHY, lw=1.4,
                label="corrected", zorder=2)
        ax.set_xlabel("Time through cycle (s)")
    a.set_ylabel("Area at x = 40 mm (mm$^2$)")
    a.set_title("One cardiac cycle")
    a.legend(loc="upper right")
    a.margins(0.04)

    b.set_xlim(0.30, 0.46)
    lo = min(d["stencil_cen"][(t > 0.30) & (t < 0.46)].min(),
             d["stencil_tra"][(t > 0.30) & (t < 0.46)].min()) * 1e6
    hi = max(d["stencil_cen"][(t > 0.30) & (t < 0.46)].max(),
             d["stencil_tra"][(t > 0.30) & (t < 0.46)].max()) * 1e6
    pad = (hi - lo) * 0.12
    b.set_ylim(lo - pad, hi + pad)
    b.set_title("Zoomed: the alternating mode")

    c.plot(d["loss_ep"], d["loss_cen"], color=STENOSED, lw=1.1, label="published")
    c.plot(d["loss_ep"], d["loss_tra"], color=HEALTHY, lw=1.1, label="corrected")
    c.set_yscale("log")
    c.set_xlabel("Epoch")
    c.set_ylabel("Training loss")
    c.set_title("The broken scheme scores lower")
    c.legend(loc="upper right")
    c.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))

    for ax, ch in zip((a, b, c), "abc"):
        letter(ax, ch)
    fig.tight_layout()
    save(fig, "fig1_time_scheme.png")


# ---------------------------------------------------------------- figure 2

def fig_volume_drift(d):
    """Velocity at both ends leaves the mean volume free; a Windkessel pins it."""
    cyc = d["drift_cyc"]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.axhline(0, color=MUTED, lw=1.0, ls="--")
    ax.plot(cyc, d["drift_vel"], color=STENOSED, lw=1.8, marker="o", ms=3.5,
            label="velocity prescribed at both ends")
    ax.plot(cyc, d["drift_wk"], color=HEALTHY, lw=1.8, marker="o", ms=3.5,
            label="3-element Windkessel outlet")
    ax.set_xlabel("Cardiac cycle")
    ax.set_ylabel("Mean area bias (%)")
    ax.set_title("A forward run needs a pressure condition")
    ax.legend(loc="upper left")
    ax.margins(0.04)
    fig.tight_layout()
    save(fig, "fig2_volume_drift.png")


# ---------------------------------------------------------------- figure 3

def fig_haemodynamics(d):
    """A 50% area lesion barely changes flow but nearly triples wall shear."""
    xh, xs = d["flow_h_x"] * 1e3, d["flow_s_x"] * 1e3
    t = d["flow_t"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0))
    (a, b), (c, e) = axs

    panels = [
        (a, d["flow_h_A0"] * 1e6, d["flow_s_A0"] * 1e6,
         "Resting area (mm$^2$)", "A 50% narrowing at mid-vessel"),
        (b, d["flow_h_upk"], d["flow_s_upk"],
         "Peak velocity (m s$^{-1}$)", "Velocity doubles through the throat"),
        (c, d["flow_h_wpk"], d["flow_s_wpk"],
         "Peak wall shear rate (s$^{-1}$)", "Peak wall shear rate nearly triples"),
    ]
    for ax, yh, ys, ylab, title in panels:
        ax.plot(xh, yh, color=HEALTHY, lw=1.6, label="Healthy")
        ax.plot(xs, ys, color=STENOSED, lw=2.0, label="Stenosed")
        ax.set_xlabel("Distance along vessel (mm)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.margins(0.04)
    a.legend()

    e.plot(t, d["flow_h_wthr"], color=HEALTHY, lw=1.6, label="Healthy")
    e.plot(t, d["flow_s_wthr"], color=STENOSED, lw=2.0, label="Stenosed")
    e.set_xlabel("Time through cycle (s)")
    e.set_ylabel("Wall shear rate (s$^{-1}$)")
    e.set_title("Wall shear rate at the throat")
    e.legend()
    e.margins(0.04)

    for ax, ch in zip((a, b, c, e), "abcd"):
        letter(ax, ch)
    fig.tight_layout()
    save(fig, "fig3_haemodynamics.png")


# ---------------------------------------------------------------- figure 4

def fig_coagulation(d):
    """The lesion concentrates fibrin; the source model decides by how much."""
    x = d["coag_x"] * 1e3
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0))
    (a, b), (c, e) = axs
    g = lambda m, t, s: d[f"coag_{m}_{t}_{s}"]

    for ax, sp, ylab, title in (
            (a, "H", "Thrombin (normalised)", "Thrombin builds at the lesion"),
            (b, "G", "Fibrinogen (normalised)", "Fibrinogen is drawn down locally")):
        ax.plot(x, g("equal_total", "healthy", sp), color=HEALTHY, lw=1.6, label="Healthy")
        ax.plot(x, g("equal_total", "stenosed", sp), color=STENOSED, lw=2.0, label="Stenosed")
        ax.set_xlabel("Distance along vessel (mm)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.margins(0.04)
    a.legend()

    for ax, mode, title in (
            (c, "equal_total", "Equal thrombin: peak 29% higher"),
            (e, "perimeter", "Thrombin per wall area: peak 3% higher")):
        ax.plot(x, g(mode, "healthy", "F"), color=HEALTHY, lw=1.6)
        ax.plot(x, g(mode, "stenosed", "F"), color=STENOSED, lw=2.0)
        ax.set_xlabel("Distance along vessel (mm)")
        ax.set_ylabel("Fibrin (normalised)")
        ax.set_title(title)
        ax.margins(0.04)

    for ax, ch in zip((a, b, c, e), "abcd"):
        letter(ax, ch)
    fig.tight_layout()
    save(fig, "fig4_coagulation.png")


# ---------------------------------------------------------------- figure 5

def fig_lesion_resolution(d):
    """Accuracy tracks nodes across the lesion, not nodes in the graph."""
    floor = -0.45
    aX, aY = d["res_a_x"], d["res_a_y"]
    bX, bY = d["res_b_x"], d["res_b_y"]
    sd = d["nodes_r2sd"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2))

    def series(ax, X, Y, col, lab, mk, err=None):
        ok = Y > floor
        ax.errorbar(X[ok], Y[ok], yerr=None if err is None else np.nan_to_num(err[ok]),
                    color=col, lw=1.8, marker=mk, ms=6, capsize=3, label=lab, zorder=3)
        for xv in X[~ok]:
            ax.plot([xv], [floor], color=col, marker=mk, ms=6, mfc="none", mew=1.5, zorder=3)
        if (~ok).any():
            ax.plot([X[~ok][-1], X[ok][0]], [floor, Y[ok][0]], color=col, lw=1.8, ls=":", zorder=2)

    series(a, aX, aY, HEALTHY, "Node count varied, σ = 5 mm", "o", sd)
    series(a, bX, bY, STENOSED, "40 nodes, lesion width varied", "s")
    a.annotate("both off scale:\n−4.3 and −16.0", xy=(2.05, floor + 0.03),
               fontsize=7, color=BODY, ha="left", va="bottom")
    a.axhline(float(d["healthy_r2"]), color=MUTED, lw=1.2, ls="--")
    a.text(1.6, 1.06, "healthy vessel", color="#6E7B76", fontsize=7, ha="left", va="bottom")
    a.set_ylim(floor - 0.1, 1.26)
    a.set_ylabel("R² of area, held-out points")
    a.set_title("Both families collapse onto one curve")
    a.legend(loc="center right", fontsize=7)

    b.plot(aX, d["res_a_n"], color=HEALTHY, lw=1.8, marker="o", ms=6)
    b.plot(bX, d["res_b_n"], color=STENOSED, lw=1.8, marker="s", ms=6)
    b.annotate("same accuracy,\n2× the nodes", xy=(3.83, 30), xytext=(5.4, 16),
               fontsize=7, color=BODY,
               arrowprops=dict(arrowstyle="-", lw=0.7, color=MUTED))
    b.set_yscale("log")
    b.set_yticks([10, 20, 40, 80])
    b.yaxis.set_major_formatter(mt.FixedFormatter(["10", "20", "40", "80"]))
    b.yaxis.set_minor_locator(mt.NullLocator())
    b.set_ylabel("Total graph nodes")
    b.set_title("The two ways of reaching a resolution")

    for ax, ch in zip((a, b), "ab"):
        ax.set_xscale("log")
        ax.set_xticks([2, 4, 8, 16])
        ax.xaxis.set_major_formatter(mt.FixedFormatter(["2", "4", "8", "16"]))
        ax.xaxis.set_minor_locator(mt.NullLocator())
        ax.set_xlabel("Nodes across the lesion (FWHM / dx)")
        ax.margins(x=0.12)
        letter(ax, ch)
    fig.tight_layout()
    save(fig, "fig5_lesion_resolution.png")


# ---------------------------------------------------------------- figure 6

def fig_node_sweep(d):
    """More nodes help, up to a point: 80 is worse than 40."""
    n, r2, sd = d["nodes_n"], d["nodes_r2"], d["nodes_r2sd"]
    loss, lsd = d["nodes_loss"], d["nodes_losssd"]
    floor = -0.25
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1))

    a.axhline(float(d["healthy_r2"]), color=MUTED, lw=1.4, ls="--")
    a.text(10, 1.05, "healthy vessel, 10 nodes", color="#6E7B76",
           fontsize=7, ha="left", va="bottom")
    ok = n > 10
    a.errorbar(n[ok], r2[ok], yerr=np.nan_to_num(sd[ok]), color=STENOSED,
               lw=1.8, marker="o", ms=5, capsize=3, zorder=3)
    a.plot([10, 20], [floor, r2[1]], color=STENOSED, lw=1.8, ls=":", zorder=2)
    a.plot([10], [floor], color=STENOSED, marker="o", ms=5, mfc="none", mew=1.4, zorder=3)
    a.annotate("−4.28", xy=(10, floor), xytext=(11.3, floor + 0.03),
               color=STENOSED, fontsize=7, va="bottom")
    a.set_ylim(floor - 0.06, 1.20)
    a.set_ylabel("R² of area, held-out points")
    a.set_title("Best at 40 nodes, worse at 80")

    b.axhline(float(d["healthy_loss"]), color=MUTED, lw=1.4, ls="--")
    b.text(10, float(d["healthy_loss"]) * 2.4, "healthy vessel, 10 nodes",
           color="#6E7B76", fontsize=7, ha="left", va="bottom")
    b.errorbar(n, loss, yerr=np.nan_to_num(lsd), color=STENOSED,
               lw=1.8, marker="o", ms=5, capsize=3)
    b.set_yscale("log")
    b.set_ylim(3e-9, 2e-4)
    b.set_ylabel("Final training loss")
    b.set_title("Loss turns upward too")

    for ax, ch in zip((a, b), "ab"):
        ax.set_xscale("log")
        ax.set_xticks([10, 20, 40, 80])
        ax.xaxis.set_major_formatter(mt.FixedFormatter(["10", "20", "40", "80"]))
        ax.xaxis.set_minor_locator(mt.NullLocator())
        ax.set_xlabel("Graph nodes along the vessel")
        ax.margins(x=0.10)
        letter(ax, ch)
    fig.tight_layout()
    save(fig, "fig6_node_sweep.png")


FIGURES = {
    1: fig_time_scheme,
    2: fig_volume_drift,
    3: fig_haemodynamics,
    4: fig_coagulation,
    5: fig_lesion_resolution,
    6: fig_node_sweep,
}


def main():
    if not DATA.exists():
        sys.exit(f"{DATA.name} not found; it must sit beside this script.")
    wanted = [int(a) for a in sys.argv[1:]] or sorted(FIGURES)
    bad = [w for w in wanted if w not in FIGURES]
    if bad:
        sys.exit(f"no such figure: {bad}; choose from {sorted(FIGURES)}")
    style()
    d = np.load(DATA)
    print(f"drawing {len(wanted)} figure(s) from {DATA.name}")
    for w in wanted:
        FIGURES[w](d)


if __name__ == "__main__":
    main()
