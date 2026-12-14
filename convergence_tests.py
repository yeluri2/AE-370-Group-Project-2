"""Verification of wave_solver.py.  Run:  python convergence_tests.py
Writes tables (CSV) and figures (PNG) to results/ and prints PASS/FAIL.
"""
import csv
import os
import numpy as np
import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wave_solver as ws

OUT = "results"
C = 340.0
L, HT, T = 1000.0, 1000.0, 3.0          # small test domain [m, m, s]
W = 2 * np.pi * 0.4                     # time frequency of manufactured solution


def save_csv(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def orders(h, e):
    return [np.nan] + list(np.log(np.array(e[:-1]) / e[1:])
                           / np.log(np.array(h[:-1]) / h[1:]))


def show(title, names, cols):
    print("\n" + title)
    print("".join(f"{n:>14s}" for n in names))
    for row in zip(*cols):
        print("".join(f"{v:14.5g}" for v in row))


def check(label, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    return ok


def mode(g):
    """A mode satisfying every boundary condition of the problem."""
    if g.left == "dirichlet":
        kx = 3 * np.pi / L
        X = np.sin(kx * (g.X + L))
    else:                                   # even about x = 0, zero at x = L
        kx = 7 * np.pi / (2 * L)
        X = np.cos(kx * g.X)
    kz = 5 * np.pi / (2 * HT)
    return X * np.cos(kz * g.Z), kx, kz


def manufactured(g, discrete):
    """p = phi(x,z) sin^2(W t), which has p = p_t = 0 at t = 0.

    discrete=False: forcing from the PDE, so the error is space + time.
    discrete=True : forcing built with the eigenvalue of L_h, so p is the exact
                    solution of the semi-discrete ODEs and the error is time only.
    """
    phi, kx, kz = mode(g)
    if discrete:
        lam = -(4 / g.dx**2 * np.sin(kx * g.dx / 2)**2
                + 4 / g.dz**2 * np.sin(kz * g.dz / 2)**2)
    else:
        lam = -(kx**2 + kz**2)

    def source(t):
        return phi * (2 * W**2 * np.cos(2 * W * t)
                      - C**2 * lam * np.sin(W * t)**2)

    return source, lambda t: phi * np.sin(W * t)**2


def grid(h, left):
    return ws.Grid(-L if left == "dirichlet" else 0.0, L, HT, h, h, left)


# ---------------------------------------------------------------- 1. space
def test_space():
    hs = [100.0, 50.0, 25.0, 12.5, 6.25]
    dt = 0.4 * hs[-1] / C                    # same small dt on every grid
    res = {}
    for left in ("dirichlet", "neumann"):
        err = []
        for h in hs:
            g = grid(h, left)
            S, exact = manufactured(g, discrete=False)
            out = ws.solve(g, C, T, dt, source=S)
            err.append(np.abs(out["p"] - exact(T)).max())
        res[left] = (err, orders(hs, err))
    cols = [hs, *res["dirichlet"], *res["neumann"]]
    names = ["h [m]", "err (Dir.)", "order", "err (sym.)", "order"]
    show("1. Spatial convergence, manufactured solution", names, cols)
    save_csv("1_spatial_convergence.csv", names, zip(*cols))
    ok = all(abs(res[k][1][-1] - 2) < 0.1 for k in res)
    return check("second order in space", ok), hs, res["dirichlet"][0]


# ---------------------------------------------------------------- 2. time
def test_time():
    g = grid(50.0, "dirichlet")
    S, exact = manufactured(g, discrete=True)
    dts, err = [0.12, 0.06, 0.03, 0.015, 0.0075], []
    used = []
    for dt in dts:
        out = ws.solve(g, C, T, dt, source=S)
        used.append(out["dt"])
        err.append(np.abs(out["p"] - exact(T)).max())
    p = orders(used, err)
    names = ["dt [s]", "error", "order"]
    show("2. Temporal convergence, exact semi-discrete solution (h = 50 m)",
         names, [used, err, p])
    save_csv("2_temporal_convergence.csv", names, zip(used, err, p))
    return check("fourth order in time", abs(p[-1] - 4) < 0.15), used, err


# ---------------------------------------------------------------- 3. energy
def pulse(g):
    return np.exp(-((g.X - 200)**2 + (g.Z - 300)**2) / (2 * 120.0**2))


def test_energy():
    g = grid(25.0, "dirichlet")
    p0 = pulse(g)
    E = lambda p, v: ws.discrete_energy(p, v, g, C)
    dts, drift = [0.03, 0.0225, 0.015, 0.01125, 0.0075, 0.005625], []
    used = []
    for dt in dts:
        out = ws.solve(g, C, 9.0, dt, p0=p0, monitor=E)   # long enough to reflect
        used.append(out["dt"])
        drift.append(np.abs(out["monitor"] / out["monitor"][0] - 1).max())
    p = orders(used, drift)
    names = ["dt [s]", "max |E/E0-1|", "order"]
    show("3. Energy conservation with S = 0 (includes wall reflections)",
         names, [used, drift, p])
    save_csv("3_energy_conservation.csv", names, zip(used, drift, p))
    ok = drift[-1] < 1e-5 and abs(p[-1] - 5) < 0.3
    return check("drift is small and vanishes at RK4's O(dt^5)", ok), used, drift


# ---------------------------------------------------------------- 4. stability
def test_stability():
    g = grid(50.0, "dirichlet")
    p0 = np.zeros(g.shape)
    p0[g.index(0.0, 500.0)] = 1.0            # excites every grid mode
    rows = []
    for courant in (0.50, 0.95, 1.00, 1.05, 1.10):
        dt = courant * ws.stable_dt(g, C)
        out = ws.solve(g, C, 300 * dt, dt, p0=p0,
                       monitor=lambda p, v: ws.discrete_energy(p, v, g, C))
        rows.append((courant, out["monitor"][-1] / out["monitor"][0]))
    names = ["dt / dt_max", "E_end / E_0"]
    show("4. Stability after 300 steps", names, list(zip(*rows)))
    save_csv("4_stability.csv", names, rows)
    ok = all(r <= 1.0 + 1e-8 for s, r in rows if s <= 1.0) and rows[-1][1] > 1e3
    return check("stable within the bound of Part 2, unstable beyond it", ok)


# ------------------------------------------------- 5. symmetry-plane shortcut
def test_symmetry():
    full = ws.Grid(-L, L, HT, 25.0, 25.0, "dirichlet")
    half = ws.Grid(0.0, L, HT, 25.0, 25.0, "neumann")
    src = []
    for g in (full, half):
        G = np.exp(-(g.X**2 + (g.Z - 200)**2) / (2 * 100.0**2))
        src.append(lambda t, G=G: G * np.sin(W * t)**2)
    a = ws.solve(full, C, 6.0, 0.03, source=src[0])["p"]
    b = ws.solve(half, C, 6.0, 0.03, source=src[1])["p"]
    diff = np.abs(a[full.nx // 2:] - b).max() / np.abs(b).max()
    print(f"\n5. Full domain vs. half domain: relative difference {diff:.2e}")
    save_csv("5_symmetry.csv", ["relative max difference"], [[diff]])
    return check("half-domain solver reproduces the full IBVP", diff < 1e-10)


def figure(hs, es, dts, et, dte, ee):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    data = [(ax[0], hs, es, 2, "h [m]", "max error", "Space"),
            (ax[1], dts, et, 4, "dt [s]", "max error", "Time"),
            (ax[2], dte, ee, 5, "dt [s]", "max |E/E0 - 1|", "Energy drift")]
    for a, x, y, p, xl, yl, title in data:
        x = np.array(x)
        a.loglog(x, y, "o-", label="computed")
        a.loglog(x, y[-1] * (x / x[-1])**p, "k--", label=f"slope {p}")
        a.set(xlabel=xl, ylabel=yl, title=title)
        a.legend()
        a.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "convergence.png"), dpi=200)
    return fig


def main():
    ok1, hs, es = test_space()
    ok2, dts, et = test_time()
    ok3, dte, ee = test_energy()
    ok4 = test_stability()
    ok5 = test_symmetry()
    figure(hs, es, dts, et, dte, ee)
    n = sum([ok1, ok2, ok3, ok4, ok5])
    print(f"\n{n}/5 verification tests passed")


if __name__ == "__main__":
    main()
