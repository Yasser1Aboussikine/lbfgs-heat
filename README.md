# L-BFGS for neural network training: 1D heat conduction

EGR 4333 Numerical Methods project (Yasser Aboussikine, Hamza Ifleh).

A small tanh network (2 → 16 → 16 → 1, 337 parameters) learns the temperature T(x, t) of a cooling rod
from samples of the exact solution of ∂T/∂t = D ∂²T/∂x². We train it with our own L-BFGS
implementation and compare it with gradient descent. PyTorch is used only for the network and its
gradients, never as an optimiser.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
uv run pytest
```

## Layout

| Path | Contents |
|---|---|
| `src/lbfgs_heat/heat.py` | Rod parameters, exact solution, input/output scaling, train/val/test data |
| `src/lbfgs_heat/model.py` | Network and the loss written as `f(θ) -> (loss, gradient)` |
| `src/lbfgs_heat/linesearch.py` | Strong Wolfe, Armijo backtracking, fixed step |
| `src/lbfgs_heat/lbfgs.py` | L-BFGS: two-loop recursion, curvature safeguard, restarts, stopping rules |
| `src/lbfgs_heat/gd.py` | Gradient descent baselines (fixed step or with a line search) |
| `src/lbfgs_heat/quadratic.py` | Quadratic test problem with a chosen condition number |
| `src/lbfgs_heat/dense_bfgs.py` | Explicit BFGS matrix, used to verify the two-loop recursion |
| `src/lbfgs_heat/metrics.py` | Errors in °C, cooling time, PDE residual |
| `src/lbfgs_heat/curvature.py` | Hessian-vector products and the largest Hessian eigenvalue (power iteration) |
| `experiments/` | One script per experiment, each writes `results/*.csv` and `figures/*.png` |
| `tests/` | Verification tests |

Every optimiser returns a `RunResult`. Its `.frame()` gives one row per iteration with the loss,
gradient norm, number of gradient evaluations, step size and (for L-BFGS) sᵀy and cos θ.

## Reproducing results

The report and slides are in `report/report.pdf` and `report/slides.pdf` (Typst sources next to them;
rebuild with `uv run python report/build.py`). Talk script and defence Q&A: [`docs/DEFENCE.md`](docs/DEFENCE.md).

Interactive optimiser explorer: open [`visualizer/index.html`](visualizer/index.html) in a browser (needs internet
for the plotting library). It animates gradient descent, Newton, BFGS and L-BFGS on 2D loss surfaces, with
sliders for the step size, condition number, L-BFGS memory, line search and start point.

Results (CSV) and figures are committed in `results/` and `figures/`. The findings are summarised in
[`docs/RESULTS.md`](docs/RESULTS.md), organised by report section. The plan is in
[`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md).

Run the scripts in this order (E02 picks the GD step that later experiments use). Times are for a
16-core laptop; jobs run 4 at a time.

| Script | What it does | Time |
|---|---|---|
| `experiments/e00_illustrations.py` | explanatory figures for the report: heat problem, network, why training is hard | 1 min |
| `experiments/e01_quadratic.py` | verification: cost vs condition number κ | 1 min |
| `experiments/e02_gd_tuning.py` | GD step sweep and the 2/λ_max stability limit | 10 min |
| `experiments/e03_main_run.py` | one L-BFGS and one GD run on the heat problem | 20 s |
| `experiments/e04_memory_sweep.py` | memory m ∈ {1, 3, 5, 10, 20} | 3 min |
| `experiments/e05_eta0_sweep.py` | initial step η0 ∈ {0.25, 1, 4} | 2 min |
| `experiments/e06_convergence.py` | tolerance ε, convergence rate, Hessian spectrum, N × width | 10 min |
| `experiments/e07_stability.py` | seeds, data noise, perturbed start, float32 vs float64 | 20 min |
| `experiments/e08_failures.py` | no line search, no safeguard, unscaled inputs, mini-batches | 15 min |
| `experiments/e09_comparison.py` | GD, GD+Armijo, L-BFGS vs SciPy, PyTorch, Adam | 15 min |
| `experiments/e10_physics.py` | cooling time, BC/IC, PDE residual, decay rate, extrapolation | 3 min |
| `experiments/slides_figures.py` | figures for the slides, including the two-weight worked example | 20 s |

```powershell
uv run python experiments/e01_quadratic.py
```

E06, E07 and E08 can redraw their figure from the saved CSVs without retraining, by passing `plot`
(for example `uv run python experiments/e07_stability.py plot`). E07 can also run only some sections
(`seeds`, `noise`, `perturbation`, `precision`).
