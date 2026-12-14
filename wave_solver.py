"""Method-of-lines solver for the 2D forced acoustic wave equation

    p_tt = c^2 (p_xx + p_zz) + S(x, z, t),   x in [x_min, x_max], z in [0, H]

Space: second-order centered differences.  Time: classical RK4 (written here,
no external time integrator).  First-order form y = [p, v], v = p_t.

Boundary conditions
    z = 0      rigid ground, p_z = 0   (ghost node: p[i,-1] = p[i,1])
    z = H      p = 0
    x = x_max  p = 0
    x = x_min  p = 0 (left="dirichlet") or p_x = 0 (left="neumann", a
               symmetry plane, valid only if S is even about x_min)
Initial conditions: p = v = 0 unless p0 / v0 are supplied.
"""
import numpy as np


class Grid:
    def __init__(self, x_min, x_max, H, dx, dz, left="dirichlet"):
        if left not in ("dirichlet", "neumann"):
            raise ValueError("left must be 'dirichlet' or 'neumann'")
        self.nx = int(round((x_max - x_min) / dx))
        self.nz = int(round(H / dz))
        if (not np.isclose(self.nx * dx, x_max - x_min)
                or not np.isclose(self.nz * dz, H)):
            raise ValueError("dx and dz must divide the domain exactly")
        self.dx, self.dz, self.left = dx, dz, left
        self.x = x_min + dx * np.arange(self.nx + 1)
        self.z = dz * np.arange(self.nz + 1)
        self.X, self.Z = np.meshgrid(self.x, self.z, indexing="ij")
        self.shape = self.X.shape

    def index(self, x, z):
        """Indices of the node at (x, z); the point must lie on the grid."""
        i = int(round((x - self.x[0]) / self.dx))
        j = int(round(z / self.dz))
        if not (np.isclose(self.x[i], x) and np.isclose(self.z[j], z)):
            raise ValueError(f"({x}, {z}) is not a grid node")
        return i, j


def laplacian(p, g):
    """Discrete Laplacian L_h p. Rows belonging to p = 0 nodes are zero."""
    idx2, idz2 = 1.0 / g.dx**2, 1.0 / g.dz**2
    out = np.empty_like(p)
    # x direction
    out[1:-1] = p[:-2] + p[2:]
    out[1:-1] -= 2.0 * p[1:-1]
    out[1:-1] *= idx2
    out[0] = 2.0 * (p[1] - p[0]) * idx2 if g.left == "neumann" else 0.0
    out[-1] = 0.0
    # z direction
    t = p[:, :-2] + p[:, 2:]
    t -= 2.0 * p[:, 1:-1]
    t *= idz2
    out[:, 1:-1] += t
    out[:, 0] += 2.0 * (p[:, 1] - p[:, 0]) * idz2      # ghost-node Neumann
    # Dirichlet nodes
    out[:, -1] = 0.0
    out[-1] = 0.0
    if g.left == "dirichlet":
        out[0] = 0.0
    return out


def rhs(y, t, g, c, source):
    """F(y, t) for y = [p, v]:  dp/dt = v,  dv/dt = c^2 L_h p + S(t)."""
    p, v = y
    F = np.empty_like(y)
    F[0] = v
    F[1] = laplacian(p, g)
    F[1] *= c**2
    if source is not None:
        F[1] += source(t)
    # p = 0 nodes never move, whatever the source says there
    F[:, -1, :] = 0.0
    F[:, :, -1] = 0.0
    if g.left == "dirichlet":
        F[:, 0, :] = 0.0
    return F


def rk4_step(y, t, dt, F):
    k1 = F(y, t)
    k2 = F(y + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = F(y + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = F(y + dt * k3, t + dt)
    k2 += k3
    k2 *= 2.0
    k1 += k2
    k1 += k4
    k1 *= dt / 6.0
    k1 += y
    return k1


def stable_dt(g, c):
    """RK4 bound dt <= sqrt(2) / (c sqrt(1/dx^2 + 1/dz^2))."""
    return np.sqrt(2.0) / (c * np.sqrt(1.0 / g.dx**2 + 1.0 / g.dz**2))


def solve(g, c, T, dt, source=None, p0=None, v0=None, observers=(),
          monitor=None):
    """March from t = 0 to t = T.

    dt is reduced if necessary so that an integer number of steps lands on T.
    source(t) returns S on the grid.  observers is a list of (x, z) nodes.
    monitor(p, v) is an optional scalar diagnostic evaluated every step.
    """
    nt = int(np.ceil(T / dt - 1e-9))
    dt = T / nt
    y = np.zeros((2,) + g.shape)
    if p0 is not None:
        y[0] = p0
    if v0 is not None:
        y[1] = v0
    y[:, -1, :] = 0.0
    y[:, :, -1] = 0.0
    if g.left == "dirichlet":
        y[:, 0, :] = 0.0

    ids = [g.index(x, z) for x, z in observers]
    t = dt * np.arange(nt + 1)
    hist = np.zeros((nt + 1, len(ids)))
    mon = np.zeros(nt + 1) if monitor else None

    def F(y_, t_):
        return rhs(y_, t_, g, c, source)

    for n in range(nt + 1):
        if n > 0:
            y = rk4_step(y, t[n - 1], dt, F)
        for m, (i, j) in enumerate(ids):
            hist[n, m] = y[0, i, j]
        if monitor:
            mon[n] = monitor(y[0], y[1])
    return {"t": t, "dt": dt, "p": y[0], "v": y[1], "obs": hist, "monitor": mon}


def discrete_energy(p, v, g, c):
    """Energy conserved exactly by the semi-discrete system when S = 0."""
    wx = np.ones(g.nx + 1)
    wz = np.ones(g.nz + 1)
    wz[0] = 0.5
    if g.left == "neumann":
        wx[0] = 0.5
    kinetic = wx @ (v**2) @ wz
    px = np.diff(p, axis=0) / g.dx
    pz = np.diff(p, axis=1) / g.dz
    potential = np.sum((px**2) @ wz) + np.sum(wx @ (pz**2))
    return 0.5 * (kinetic + c**2 * potential) * g.dx * g.dz
