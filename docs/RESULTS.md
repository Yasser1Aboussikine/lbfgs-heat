# Results summary

All numbers come from `results/` and every figure is in `figures/`. Medians over seeds unless stated.
"Loss" is the scaled MSE (temperatures divided by 60 °C), and errors are in °C against the exact solution
on the 101 × 61 test grid. The cost unit is one **gradient evaluation**: one forward and backward pass
over the 1 000 training points.

Headline: on this problem L-BFGS reaches 0.1 °C accuracy in about **600 gradient evaluations (0.5 s)**.
GD with its best fixed step is still at **0.6 °C after 20 000**, and Adam needs **about 13 400** (80 % of seeds).

---

## §2 Method verification

| Check | Result |
|---|---|
| Two-loop recursion vs explicit BFGS matrix (m = 1, 3, 10) | agree to 1e-10 relative |
| Autograd gradient vs central finite differences | agree to 1e-5 relative |
| Hessian-vector product vs finite differences | 4e-11 relative error |
| Strong Wolfe and Armijo conditions on returned steps | always hold (tests) |
| Rosenbrock from (−1.2, 1) | reaches (1, 1), similar cost to SciPy |
| Quadratic, κ = 1e3: iterations ours vs SciPy L-BFGS-B | 241 vs 221 |
| Heat network: evaluations to loss 1e-5, ours / SciPy / PyTorch (E09) | **333 / 329 / 327** |

**E01, quadratic with condition number κ** (n = 337, ‖g‖ < 1e-6), gradient evaluations
([figure](../figures/e01_quadratic.png)):

| κ | GD, optimal α | GD + Armijo | L-BFGS m=5 | m=10 | m=20 |
|---|---|---|---|---|---|
| 1e1 | 74 | 131 | 30 | 31 | 31 |
| 1e2 | 659 | 1 202 | 100 | 99 | 95 |
| 1e3 | 5 979 | 11 818 | 295 | 324 | 280 |
| 1e4 | 68 969 | 89 039 | 862 | 1 035 | 852 |

GD's cost grows like κ, as theory predicts (contraction (κ−1)/(κ+1) per step). L-BFGS's cost grows like
roughly √κ. At κ = 1e4, L-BFGS stops with "line search failed" at ‖g‖ ≈ 1e-6: the decrease in f is below
double-precision round-off, so the 1e-6 target is at the precision limit there.

---

## §3 Parametrisation (two required numerical-parameter studies)

**GD learning rate (E02)**, 5 seeds, 20 000 evaluations ([figure](../figures/e02_gd_sweep.png)):
- λ_max(∇²L) at the initial weights = 5.45, so the stability limit is α < 2/λ_max = **0.37**.
- α ≤ 0.3: stable. α = 0.5: 3 of 5 seeds diverge. α ≥ 0.7: all seeds diverge. The divergence threshold
  matches the theory.
- Best α = **0.1** (val loss 1.2e-4, test RMSE 0.61 °C). This is the GD baseline everywhere else.
- **Edge of stability:** for α = 0.2, 0.3, 0.5 the final λ_max is 9.99, 6.66 and 4.02, which is exactly
  2/α. GD moves the weights until the curvature sits at its own stability limit.

**L-BFGS memory m (E04)**, 10 seeds ([figure](../figures/e04_memory.png)):

| m | evals to loss 1e-5 | evals to 0.1 °C | final RMSE (°C) | max error (°C) | stored floats |
|---|---|---|---|---|---|
| 1 | 1 295 | 2 984 | 0.033 | 0.50 | 674 |
| 3 | 784 | 1 878 | 0.033 | 0.46 | 2 022 |
| 5 | 522 | 1 110 | 0.019 | 0.31 | 3 370 |
| 10 | 333 | 610 | 0.012 | 0.15 | 6 740 |
| 20 | 230 | 373 | 0.012 | 0.15 | 13 480 |

More memory always lowers the cost, but final accuracy stops improving at m = 10. Line-search evaluations per
iteration stay at about 1.1, no updates are skipped, and the time per evaluation is unchanged (the two-loop
cost O(mn) is tiny next to a forward/backward pass). m = 10 is the default.

**Initial step η0 (E05)**, 10 seeds ([figure](../figures/e05_eta0.png)):

| η0 | evals to loss 1e-5 | iterations | line-search evals / iteration | final RMSE (°C) |
|---|---|---|---|---|
| 0.25 | 565 | 7 119 | 1.02 | 0.019 |
| **1** | **333** | 4 469 | 1.12 | **0.012** |
| 4 | 423 | 3 581 | 1.77 | 0.013 |

η0 = 1 is best: with H0 = γI the quasi-Newton step already has the right length. η0 = 4 needs
backtracking (1.8 evaluations per iteration). η0 = 0.25 is accepted at once, because the c2 = 0.9 curvature
condition is loose, but the steps are short, so it needs 60 % more iterations.

---

## §4 Convergence, stability and error

**Tolerance refinement (E06)**, 5 seeds, one run each with ε = 1e-9; stopping at each ε is read from the run
([figure](../figures/e06_convergence.png)):

| ε | evals | test RMSE (°C) |
|---|---|---|
| 1e-2 | 26 | 3.29 |
| 1e-3 | 120 | 0.71 |
| 1e-4 | 472 | 0.15 |
| 1e-5 | 1 481 | 0.047 |
| **1e-6** | 4 795 | **0.012** |
| 1e-7, 1e-8 | not reached in 10 000 iterations | 0.007 at the last iterate |

The test error tracks the training error, so there is no overfitting, and it falls about 3× per decade of ε
down to ε = 1e-6. Below that, progress is very slow, which justifies ε = 1e-6 as the default.

**Why the tail is slow (E06):**
- The observed linear rate near the end is r ≈ 0.9993 per iteration, and the median ratio ‖g_{k+1}‖/‖g_k‖ ≈ 1.02.
- Hessian at the solution: λ_max = 42, smallest positive eigenvalue 4.5e-11, and **117 slightly negative
  eigenvalues** (as low as −2.8e-6). The condition number is about 1e12.
- So the network is over-parameterised with near-flat directions. The minimiser is not isolated, the
  strong-convexity assumption behind the R-linear rate (Liu & Nocedal 1989) does not hold, and only
  convergence to a stationary point can be expected.
- The **Zoutendijk condition** holds in practice: cos θ_k > 0 at every iteration (minimum 8e-4, median
  0.016), and 100 % of curvature pairs are stored.

**Model refinement (E06):** test RMSE (°C), median of 5 seeds:

| N \ width | 8 | 16 | 32 |
|---|---|---|---|
| 125 | 0.058 | 0.051 | 0.053 |
| 250 | 0.020 | 0.013 | 0.018 |
| 500 | 0.013 | 0.016 | 0.012 |
| 1 000 | 0.014 | 0.012 | 0.013 |
| 4 000 | 0.016 | 0.011 | 0.010 |

Above N ≈ 500 the error is about 0.01 °C for every width. That floor is set by the optimisation budget and
tolerance, not by the data or the network size.

**Stability across seeds (E07)**, 20 seeds, 20 000 evaluations ([figure](../figures/e07_stability.png)):
L-BFGS 0.012 °C (IQR 0.010–0.014), max error 0.15 °C. GD 0.62 °C (IQR 0.60–0.75), max error 5.3 °C.
No run of either method ended above 1 °C.

**Data noise σ (E07)**, test RMSE against the *clean* truth (°C):

| σ (°C) | 0 | 0.1 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| L-BFGS (ours) | 0.012 | 0.024 | 0.117 | 0.274 | 0.566 |
| SciPy L-BFGS-B | 0.024 | 0.034 | 0.100 | 0.340 | 0.832 |
| GD (fixed budget) | 0.61 | 0.78 | 0.63 | 0.78 | 0.79 |

Two independent L-BFGS codes, both run to convergence, give the same error growth. It stays below
σ·√(p/N) ≈ 0.58σ, the level expected when p parameters fit noise. So **the error growth is sensitivity of the
least-squares problem, not instability of our algorithm**. GD's error does not change with σ because its
optimisation error (about 0.6 °C) is larger than the noise effect.

**Tiny perturbations of the initial weights (E07):**

| relative change to θ0 | 0 | 1e-12 | 1e-8 | 1e-4 |
|---|---|---|---|---|
| change in final weights | 0 | 11 % | 19 % | 10 % |
| max change in predicted T (°C) | 0 | 0.031 | 0.068 | 0.047 |
| test RMSE (°C) | 0.012 | 0.014 | 0.011 | 0.014 |

A perturbation as small as 1e-12 sends the iterates to a different minimiser, because the loss surface is
non-convex with flat valleys. The *predictions* still agree to within 0.07 °C. The weights are not
identifiable, but the temperature field is stable, and that is the quantity we care about.

**Precision (E07)**, 10 seeds, ε = 1e-12 (unreachable on purpose):
- float32: every run stops with "line search failed" after about 2 500 evaluations, at 0.024 °C.
- float64: keeps improving until the 10 000-iteration limit, reaching 0.007 °C.

In float32, decreases in f smaller than about 1e-7·|f| cannot be detected, which limits the achievable
accuracy. This is why we use double precision.

**Failure cases (E08)** ([figure](../figures/e08_failures.png)):

| Case | Outcome |
|---|---|
| Fixed step η = 4, no line search | diverges (loss → ∞) within about 320 evaluations, all seeds |
| Fixed step η = 1, no line search | works (0.019 °C) because H0 = γI scales the step; the line search is a safeguard here, not the main cost |
| Armijo only, curvature safeguard off, heat network | same as on: sᵀy ≤ 0 never occurred on this problem |
| Double well, safeguard off, restarts on | stores about 4 pairs with sᵀy < 0 per run → uphill directions → restarts rescue it |
| Double well, safeguard **and** restarts off | line search fails on all seeds at f ≈ −17 (minimum −84.25), ‖g‖ ≈ 4.5 |
| Unscaled inputs (x in m, t in s) | λ_max rises from 5.4 to 162. L-BFGS reaches only 5.2 °C (vs 0.012), and GD's best is 9.8 °C |
| Mini-batch (64 points) L-BFGS | line search fails after about 8 epochs at 8.8 °C. Mini-batch SGD keeps going to 0.68 °C after 1 280 epochs |

---

## §5 Comparison (E09)

10 seeds, 20 000-evaluation budget ([figure](../figures/e09_comparison.png)):

| Method | evals to loss 1e-5 | evals to 0.5 °C | evals to 0.1 °C | reached 0.1 °C | RMSE after 500 / 2 000 / 20 000 evals (°C) | ms / eval | time to 0.1 °C |
|---|---|---|---|---|---|---|---|
| GD (best α = 0.1) | — | — | — | 0 % | 3.81 / 2.00 / 0.62 | 0.50 | — |
| GD + Armijo | — | — | — | 0 % | 3.62 / 1.90 / 0.74 | 0.48 | — |
| Adam (lr 1e-3) | 7 378 | 3 612 | 13 429 | 80 % | 3.51 / 1.18 / 0.071 | 0.58 | 7.7 s |
| **L-BFGS (ours)** | **333** | **137** | **610** | **100 %** | **0.13 / 0.034 / 0.012** | 0.80 | **0.49 s** |
| SciPy L-BFGS-B | 329 | 147 | 585 | 100 % | 0.12 / 0.029 / 0.025 | 0.70 | 0.41 s |
| PyTorch LBFGS | 327 | 149 | 601 | 100 % | 0.13 / 0.050 / 0.047 | 0.75 | 0.45 s |

- GD + Armijo is no better than tuned GD. The gain comes from **curvature information**, not from step-size control.
- An L-BFGS evaluation costs about 1.6× a GD evaluation (line search bookkeeping, two-loop recursion, Python
  overhead), but to reach 0.1 °C L-BFGS needs 22× fewer than Adam, and GD never gets there.
- PyTorch's LBFGS stalls near 0.05 °C after about 1 300 evaluations. Our implementation, with its stall and
  restart rules, keeps improving to 0.012 °C.
- **When L-BFGS is worth it:** full-batch, smooth, small-to-medium n, high accuracy. **When it is not:**
  mini-batch/stochastic training (E08), or when a rough fit is enough.

---

## §6 Physical validation (E10)

10 seeds; L-BFGS vs GD ([figure](../figures/e10_physics.png)):

| Check | L-BFGS | GD | Exact / ideal |
|---|---|---|---|
| Centre cools to 30 °C at | **453.64 s** | 464.18 s | 453.86 s |
| Test RMSE / max error (°C) | 0.012 / 0.15 | 0.62 / 5.3 | 0 |
| Max boundary error, T(0,t) and T(L,t) (°C) | 0.15 | 5.3 | 0 |
| Max initial-condition error (°C) | 0.15 | 5.3 | 0 |
| RMS PDE residual / RMS ∂T/∂t | 3.1 % | 41 % | 0 |
| Fitted decay rate of the centre (1/s) | 3.948e-3 (−0.004 %) | 3.937e-3 (−0.3 %) | 3.948e-3 |
| Max asymmetry T̂(x) − T̂(L−x) (°C) | 0.11 | 1.6 | 0 |
| Max error extrapolating to t ∈ [600, 1 200] s (°C) | 4.0 | 25.5 | — |

- The L-BFGS surrogate answers the engineering question to within 0.2 s.
- It satisfies the heat equation to 3 % even though the PDE was never used in training, and it recovers
  the physical decay rate Dπ²/L².
- The largest errors are at the boundaries and at t = 0: there the conditions are learned from samples, not imposed.
- **Limitation:** like any data-driven fit, the surrogate does not extrapolate. Beyond the 600 s training
  window, GD's network even predicts temperatures below the 20 °C boundary.
