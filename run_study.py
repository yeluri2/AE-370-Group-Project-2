"""Which dx and dt are needed for the launch-noise problem?

    python run_study.py            full study, h = 200, 100, 50 m  (~5 min)
    python run_study.py --quick    h = 200, 100 m only             (~1 min)

Every run is compared with the semi-analytic solution in problem.exact_ground.
The half domain x >= 0 is used (test 5 shows it equals the full domain).
"""
import hashlib
import os
import sys
import time
import numpy as np
import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import problem as P
import wave_solver as ws
from convergence_tests import save_csv, show

OUT = "results"


def simulate(h, courant):
    """Run (or reload) one simulation; returns observer histories at z = 0."""
    src_bytes = b"".join(open(m.__file__, "rb").read() for m in (ws, P))
    key = hashlib.md5(src_bytes).hexdigest()[:8]
    path = os.path.join(OUT, "cache", f"h{h:g}_C{courant:g}_{key}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    g = ws.Grid(0.0, P.X_MAX, P.H, h, h, "neumann")
    tic = time.time()
    out = ws.solve(g, P.C, P.T_END, courant * h / P.C,     # courant = c dt / h
                   source=P.make_source(g),
                   observers=[(x, 0.0) for x in P.OBS_X])
    d = dict(t=out["t"], obs=out["obs"], dt=out["dt"],
             seconds=time.time() - tic, nodes=g.shape[0] * g.shape[1])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **d)
    print(f"  h={h:g} m, c dt/h={courant:g}: {d['seconds']:.0f} s")
    return d


def errors(d):
    """Per observer: max error and peak-amplitude error, both relative [%]."""
    rows = []
    for m, x in enumerate(P.OBS_X):
        ex = P.exact_ground(x, d["t"])
        num = d["obs"][:, m]
        scale = np.abs(ex).max()
        rows.append((100 * np.abs(num - ex).max() / scale,
                     100 * (np.abs(num).max() / scale - 1)))
    return np.array(rows)


def main(quick=False):
    hs = [200.0, 100.0] if quick else [200.0, 100.0, 50.0]
    km = [int(x / 1000) for x in P.OBS_X]

    # ---- grid spacing (c dt / h = 0.5 throughout)
    runs = {h: simulate(h, 0.5) for h in hs}
    err = {h: errors(runs[h]) for h in hs}
    names = ["h [m]", "x [km]", "max err %", "peak err %", "order"]
    rows = []
    for k, h in enumerate(hs):
        for m in range(len(km)):
            order = (np.log(err[hs[k - 1]][m, 0] / err[h][m, 0])
                     / np.log(hs[k - 1] / h)) if k else np.nan
            rows.append((h, km[m], *err[h][m], order))
    show("A. Grid spacing: error against the semi-analytic solution",
         names, list(zip(*rows)))
    save_csv("6_grid_spacing_study.csv", names, rows)
    cost = [(h, float(runs[h]["dt"]), int(runs[h]["nodes"]),
             float(runs[h]["seconds"])) for h in hs]
    save_csv("7_cost.csv", ["h [m]", "dt [s]", "nodes", "wall time [s]"], cost)

    # ---- time step (h = 100 m)
    Cs = [0.25, 0.5, 0.9]
    tr = {s: simulate(100.0, s) for s in Cs}
    ref = simulate(100.0, 0.125)             # temporal reference, same grid
    rows = []
    for s in Cs:
        diff = max(
            100 * np.abs(tr[s]["obs"][:, m]
                         - np.interp(tr[s]["t"], ref["t"], ref["obs"][:, m])).max()
            / np.abs(ref["obs"][:, m]).max() for m in range(len(km)))
        rows.append((s, float(tr[s]["dt"]), errors(tr[s])[:, 0].max(), diff))
    names = ["c dt / h", "dt [s]", "total err %", "time-only %"]
    show("B. Time step at h = 100 m (worst observer)", names, list(zip(*rows)))
    save_csv("8_time_step_study.csv", names, rows)
    # "time-only" includes a little linear-interpolation error from comparing
    # histories sampled at different times, so it is an upper bound.

    # ---- figures
    fine = runs[hs[-1]]
    fig1, axes = plt.subplots(len(km), 1, figsize=(9, 11))
    for m, (ax, x) in enumerate(zip(axes, P.OBS_X)):
        ex = P.exact_ground(x, fine["t"])
        arrive = np.hypot(x, P.Z_SRC) / P.C + P.T0
        for h in hs:
            ax.plot(runs[h]["t"], runs[h]["obs"][:, m], lw=1, label=f"h = {h:g} m")
        ax.plot(fine["t"], ex, "k--", lw=1, label="semi-analytic")
        ax.set(xlim=(arrive - 10, arrive + 18), ylabel="p [Pa]",
               title=f"x = {km[m]} km")
        ax.grid(alpha=0.3)
    axes[0].legend(ncol=4, fontsize=8)
    axes[-1].set_xlabel("t [s]")
    fig1.tight_layout()
    fig1.savefig(os.path.join(OUT, "observer_histories.png"), dpi=200)

    fig2, ax = plt.subplots(figsize=(6, 4.2))
    for m in range(len(km)):
        ax.loglog(hs, [err[h][m, 0] for h in hs], "o-", label=f"{km[m]} km")
    ax.loglog(hs, err[hs[-1]][-1, 0] * (np.array(hs) / hs[-1])**2, "k--",
              label="slope 2")
    ax.axhline(5, color="gray", ls=":", label="5 % target")
    ax.set(xlabel="h = dx = dz [m]", ylabel="max error / peak [%]")
    ax.set_xticks(hs, [f"{h:g}" for h in hs])
    ax.minorticks_off()
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUT, "error_vs_h.png"), dpi=200)
    return fig1, fig2


if __name__ == "__main__":
    main("--quick" in sys.argv)
