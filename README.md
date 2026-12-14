# AE 370 Project 2: launch-noise propagation (Part 3, implementation)

Solves `p_tt = c^2 (p_xx + p_zz) + S(x,z,t)` with second-order centered
differences and classical RK4, both implemented from scratch.

## Quick start
Requires Python 3.9 or newer and about 2 GB of free memory.

    pip install -r requirements.txt
    python convergence_tests.py     # verification, a few seconds
    python run_study.py             # dx and dt study, about 5 min
    python run_study.py --quick     # preview without h = 50 m, about 1 min

Run the commands from the repository root. Output is written to `results/`.

## Files
| File | Contents |
|---|---|
| `wave_solver.py` | grid, Laplacian and boundary conditions, RK4, time march, energy |
| `problem.py` | physical parameters, source, independent semi-analytic solution |
| `convergence_tests.py` | verification tests 1-5 |
| `run_study.py` | grid spacing and time step study |
| `results/` | tables (CSV) and figures (PNG) |
| `report/part3.tex` | draft of the Part 3 report section |

Simulations are cached in `results/cache/`; the cache is invalidated
automatically when `wave_solver.py` or `problem.py` changes.

## Results
![Convergence in space, time and energy](results/convergence.png)

![Error against grid spacing](results/error_vs_h.png)

![Observer pressure histories](results/observer_histories.png)

## Modelling assumptions (not fixed by Parts 1-2: group should confirm)
| Quantity | Value |
|---|---|
| sound speed c | 340 m/s |
| source | Gaussian (sigma = 300 m) at 100 m height, plus ground image |
| time dependence | Ricker pulse, centre 0.1 Hz, delayed 15 s |
| amplitude | 1 Pa/s^2 (arbitrary: pressures are **not** calibrated to SLS data) |
| domain | abs(x) <= 60 km, 0 <= z <= 30 km, t <= 180 s |
| observers | ground, x = 12, 20, 30, 40, 50 km |

`run_study.py` simulates x >= 0 with a symmetry condition at x = 0; test 5
shows this matches the full domain of Part 1.

## Recommended production settings
h = dx = dz = 50 m, c dt / h = 0.5 (dt = 0.0735 s): maximum error below 5 %
of peak pressure at every observer.

## Generative AI use
Claude (Anthropic) wrote the initial code, tests, figures and Part 3 draft from
the group's Parts 1-2, and proposed the source and parameter values above.
*Group: review, and add how you checked and changed it.*
