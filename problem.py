"""Physical parameters of the launch-noise problem and its reference solution.

The source shape and all numbers below are MODELLING ASSUMPTIONS (Parts 1-2
do not fix them).  Change them here; every script reads from this file.
"""
import numpy as np
from scipy.special import j0      # Bessel function, used only in the reference

C = 340.0                # sound speed [m/s]
F0 = 0.1                 # Ricker centre frequency of the source [Hz]
T0 = 1.5 / F0            # source delay [s], so that S(t=0) is ~0
SIGMA = 300.0            # source Gaussian radius [m]
Z_SRC = 100.0            # source height [m]
AMP = 1.0                # source amplitude [Pa/s^2] (problem is linear)

X_MAX = 60_000.0         # domain half-width [m]
H = 30_000.0             # domain height [m]
T_END = 180.0            # final time [s]
OBS_X = [12_000.0, 20_000.0, 30_000.0, 40_000.0, 50_000.0]   # ground observers


def ricker(t):
    a = (np.pi * F0 * (t - T0))**2
    return (1.0 - 2.0 * a) * np.exp(-a)


def source_shape(X, Z):
    """Gaussian at (0, Z_SRC) plus its ground image, so that dS/dz = 0 at z=0."""
    return AMP * (np.exp(-(X**2 + (Z - Z_SRC)**2) / (2 * SIGMA**2))
                  + np.exp(-(X**2 + (Z + Z_SRC)**2) / (2 * SIGMA**2)))


def make_source(g):
    G = source_shape(g.X, g.Z)
    return lambda t: G * ricker(t)


def exact_ground(x, t, dk=4e-6, kmax=7.0 / SIGMA):
    """Semi-analytic solution on z = 0 for the UNBOUNDED half plane.

    Fourier (Hankel) transform of a radial Gaussian source; once the source has
    died out the time integral is the Fourier transform of the Ricker pulse:
        p = 2 (sigma^2 A / c) Int exp(-sigma^2 k^2/2) J0(k r) R(ck/2pi)
                                  sin(ck (t - T0)) dk
    The factor 2 is source + image (equal distance from a ground observer).
    Valid at observers the wave has not reached before t = 2*T0 (here r > 10.2 km).
    Uses none of the finite-difference code.
    """
    r = np.hypot(x, Z_SRC)
    if r < 2 * T0 * C:
        raise ValueError("observer too close for this formula")
    k = np.arange(dk, kmax, dk)
    f = C * k / (2 * np.pi)
    R = 2.0 * f**2 / (np.sqrt(np.pi) * F0**3) * np.exp(-(f / F0)**2)
    w = np.exp(-0.5 * (SIGMA * k)**2) * j0(k * r) * R * dk
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    late = np.where(t > 2 * T0)[0]
    for s in range(0, late.size, 200):            # chunked to save memory
        ii = late[s:s + 200]
        out[ii] = np.sin(np.outer(t[ii] - T0, C * k)) @ w
    return 2.0 * AMP * SIGMA**2 / C * out
