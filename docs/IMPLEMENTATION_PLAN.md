# Implementation Plan: L-BFGS for Neural Network Training (1D Heat Conduction Surrogate)

EGR 4333, Numerical Methods for Engineers: Yasser Aboussikine & Hamza Ifleh

This plan turns the proposal (Nov 11, 2026) into concrete code, experiments, figures and report sections. Every
experiment is tied to the grading section of the project description it serves (§1–§6).

---

## 0. Decisions to fix before writing code

These are left open in the proposal. Decide them now and state them in the report.

| Item | Recommendation | Why |
|---|---|---|
| Simulation duration `t_end` | **600 s** | Diffusive time scale τ = L²/(Dπ²) ≈ 253 s, so 600 s ≈ 2.4τ. The centre cools from 80 °C to about 25.6 °C, so the whole transient is covered without a long flat tail. |
| Floating point | **float64 everywhere** (`torch.set_default_dtype(torch.float64)`) | Line searches and tolerances like ε = 1e-8 need double precision. Keep float32 only as a failure case (§4). |
| Input scaling | x̃ = 2x/L − 1, t̃ = 2t/t_end − 1 | Raw t is about 1000× larger than x, which makes the loss badly conditioned. Unscaled inputs become a separate *challenging case*. |
| Output scaling | T̃ = (T − 20)/60 ∈ [0, 1] | Loss is O(1) at the start. **All reported errors are converted back to °C.** |
| Data | Train N = 1000 points, uniform random in [0,L]×[0,t_end]. Validation: 200 random points. Test: 101×61 uniform grid (Δx = 5 mm, Δt = 10 s). | Matches the proposal. The grid makes error maps and physics checks easy. |
| Network | 2 → 16 → 16 → 1, tanh, Xavier init. **n = 337 parameters** (48 + 272 + 17). | Small enough to also build a dense BFGS matrix (337×337) for verification. |
| Cost unit | **One gradient evaluation** = one forward and backward pass over the full batch (`nfev`) | Fair across GD and L-BFGS. Wall time is reported too, with `torch.set_num_threads(1)`. |
| Seeds | 10 seeds for each configuration (20 for the main comparison) | Report median and interquartile range, plus a failure rate. |

Engineering question to answer in §6, besides the optimizer question: *"When does the rod centre cool to 30 °C?"*
The exact answer is t* = −(L²/(Dπ²)) ln(10/60) ≈ **453.9 s**. The surrogate's prediction gives a physical,
interpretable accuracy check.

---

## 1. Repository layout

```
lbfgs-heat/
├── README.md                 # setup + one command per figure/table
├── requirements.txt          # numpy, torch, scipy, matplotlib, pandas, pytest
├── config.py                 # dataclasses: PhysicalParams, DataParams, NetParams, LBFGSParams, GDParams
├── src/
│   ├── heat.py               # exact solution, sampling, splits, noise, (de)normalisation
│   ├── model.py              # MLP, flatten/unflatten θ, make_objective() -> f(θ) = (loss, grad), eval counter
│   ├── linesearch.py         # backtracking Armijo; strong Wolfe (bracket + zoom, cubic interpolation)
│   ├── lbfgs.py              # OUR L-BFGS: history, two-loop recursion, safeguards, stopping, logging
│   ├── gd.py                 # GD fixed step; GD + Armijo backtracking
│   ├── dense_bfgs.py         # explicit BFGS H-update (verification only)
│   ├── metrics.py            # RMSE, max error, rel. L2, BC/IC error, PDE residual, cooling time
│   └── history.py            # per-iteration log record -> pandas DataFrame
├── experiments/
│   ├── e01_quadratic.py      # verification vs κ
│   ├── e02_gd_tuning.py      # learning-rate sweep for the baseline
│   ├── e03_main_run.py       # reference L-BFGS and GD runs, error maps
│   ├── e04_memory_sweep.py   # m ∈ {1,3,5,10,20}
│   ├── e05_eta0_sweep.py     # η0 ∈ {0.25,1,4}
│   ├── e06_tolerance.py      # ε refinement study + N / width refinement
│   ├── e07_stability.py      # seeds, data noise, float32 vs float64
│   ├── e08_failures.py       # fixed step without line search, no curvature safeguard, unscaled inputs, minibatch
│   ├── e09_comparison.py     # GD vs GD+Armijo vs L-BFGS vs references, equal budget and target error
│   ├── e10_physics.py        # cooling time, PDE residual, limiting cases
│   └── run_all.py
├── tests/                    # pytest, see §3
├── results/                  # raw CSV/JSON per run (never edited by hand)
├── figures/                  # PDF/PNG generated from results/
└── report/                   # LaTeX report + slides
```

Rule: **each figure is produced by one script from saved CSVs**. Training and plotting are separate, so plots can
be restyled without retraining. Record the git commit hash and config in each results file.

---

## 2. Core implementation (written by us)

### 2.1 Objective wrapper (`model.py`)
- `make_objective(model, X, Y)` returns `f(theta) -> (loss: float, grad: np.ndarray|Tensor)`:
  `vector_to_parameters(theta)` → forward → MSE → `autograd.grad` → `parameters_to_vector(grads)`.
- Keep an internal counter `nfev`, incremented on each call. Budgets and comparisons use this counter.
- PyTorch only supplies the network and the gradients. **`torch.optim` is never used by our optimisers.**

### 2.2 Line searches (`linesearch.py`)
1. **Backtracking Armijo**: start at η0, accept if f(θ+ηp) ≤ f + c1·η·gᵀp, otherwise η ← ρη (ρ = 0.5, c1 = 1e-4, max 30).
2. **Strong Wolfe** (Nocedal & Wright Alg. 3.5 + 3.6, `zoom`):
   - sufficient decrease f(θ+ηp) ≤ f + c1 η gᵀp, c1 = 1e-4
   - curvature |∇f(θ+ηp)ᵀp| ≤ c2 |gᵀp|, c2 = 0.9
   - bracketing phase with expansion factor 2 (up to η_max), then `zoom` with cubic interpolation and a bisection
     fallback. At most 20–25 evaluations. If it fails, return a flag (do not silently accept the step).
   - Reuse the gradient computed at the accepted point. The solver must not recompute it (saves one nfev per iteration).

### 2.3 L-BFGS (`lbfgs.py`)

```
Input: θ0, m, η0, ε, max_iter, max_nfev, line_search ∈ {wolfe, armijo, none}
f0, g0 ← f(θ0);  S, Y ← empty deques (maxlen m)
for k = 0, 1, 2, ...
    if ‖g_k‖₂ < ε·max(1, ‖g_0‖)?  (see stopping rules)  → stop "converged"
    p_k ← −TwoLoop(g_k, S, Y)
    if g_kᵀp_k ≥ −δ‖g_k‖‖p_k‖:            # not a descent direction
        clear S, Y;  p_k ← −g_k            # restart
    η_init ← η0  (k = 0: η0 · min(1, 1/‖g_0‖₁) so the first step is not huge)
    η_k, f_{k+1}, g_{k+1}, ok ← LineSearch(θ_k, p_k, η_init)
    if not ok: clear memory, retry once with p = −g; if it fails again → stop "line-search failure"
    s_k ← η_k p_k;  y_k ← g_{k+1} − g_k;  θ_{k+1} ← θ_k + s_k
    if s_kᵀy_k > ε_curv · ‖s_k‖‖y_k‖:  append (s_k, y_k)  # curvature safeguard, ε_curv = 1e-10
    else: count skipped update
    log(k, nfev, f, ‖g‖, η_k, cosθ_k, s_kᵀy_k, γ_k, time)

TwoLoop(g, S, Y):
    q ← g
    for i = newest … oldest:  ρ_i = 1/(y_iᵀs_i);  α_i = ρ_i s_iᵀq;  q ← q − α_i y_i
    γ ← s_{newest}ᵀy_{newest} / y_{newest}ᵀy_{newest}   (γ = 1 if memory empty)
    r ← γ q
    for i = oldest … newest:  β = ρ_i y_iᵀr;  r ← r + s_i (α_i − β)
    return r          # = H_k g
```

**Stopping rules, all logged (justify them in §4):**
1. ‖∇L‖₂ < ε (absolute, the main test. Also try relative ε·‖g0‖ and report which one you use and why).
2. Loss stagnation: |f_k − f_{k+1}| ≤ ftol·max(|f_k|, |f_{k+1}|, 1) for 10 consecutive iterations (ftol ≈ 1e-14).
3. max_iter or max_nfev budget.
4. Line-search failure (usually means precision has been reached. This is diagnostic in the float32 case).

Note on stopping: L is a mean of squared errors, so ‖∇L‖ has units of the scaled loss. Convert ε into a
meaningful number: once the fit is near a minimiser, the loss gap ≈ ‖g‖²/(2λ_min), and the λ_min of the Hessian
can be estimated with the dense BFGS matrix or a Lanczos run. Use this argument to choose ε ≈ 1e-6 as the default.

### 2.4 Baselines (`gd.py`)
- **GD, fixed step α**: θ ← θ − α∇L. Tune α on a log grid {1e-3, 3e-3, …, 3}. The baseline is the
  **best stable α** (lowest validation loss at a fixed budget). Show the whole sweep so the baseline cannot be
  called a strawman.
- **GD + Armijo backtracking**: uses the same line search as L-BFGS. Comparing it with L-BFGS isolates the
  benefit of *curvature information* from the benefit of *step-size control*. This is a key point for the defence.
- **Independent references (comparison only, not part of our method):** `scipy.optimize.minimize(method="L-BFGS-B")`
  and `torch.optim.LBFGS(line_search_fn="strong_wolfe")` on the same objective. Similar nfev counts and final
  losses support the correctness of our implementation.
- Optional: Adam (lr 1e-3) as the "what practitioners use" reference.

---

## 3. Verification (do this before any neural-network runs)

| Test | Pass criterion |
|---|---|
| `test_two_loop_vs_dense`: random SPD-curvature pairs (sᵢ, yᵢ). Build H explicitly with the BFGS update H₊ = (I−ρsyᵀ)H(I−ρysᵀ) + ρssᵀ starting from γI, using the last m pairs. Compare with TwoLoop(g). | rel. error < 1e-12 |
| `test_gradcheck`: autograd gradient vs central finite differences on the MLP loss (float64) | rel. error < 1e-6 |
| `test_wolfe`: the returned η satisfies both strong Wolfe inequalities on Rosenbrock and on the MLP loss | always |
| `test_quadratic_exact`: n = 50, exact line search; BFGS should terminate in ≤ n iterations (equivalent to CG) | ‖z−z*‖ < 1e-10 |
| `test_rosenbrock`: from (−1.2, 1), our L-BFGS reaches (1, 1) with a similar iteration count to scipy | ‖z−z*‖ < 1e-8 |

### Experiment E01: quadratic f(z) = ½zᵀAz − bᵀz (proposal "Verification")
- A = Q diag(λ) Qᵀ, Q random orthogonal (QR of a Gaussian matrix), λ log-spaced in [1, κ]; n = 337 to match the network.
- κ ∈ {10, 1e2, 1e3, 1e4, 1e6}. Methods: GD with α = 2/(λmin+λmax) (optimal step), GD+Armijo, L-BFGS (m = 5, 10, 20).
- Measure iterations / nfev to reach ‖g‖ < 1e-8 and the error ‖z_k − z*‖ (z* = A⁻¹b via `np.linalg.solve`).
- **Compare with theory**: GD error contracts by (κ−1)/(κ+1) per iteration, so it needs about (κ/2) ln(1/ε)
  iterations. Overlay the theoretical line on the measured log-error curve. L-BFGS iteration counts should grow
  much more slowly with κ. Estimate the observed rate from consecutive error ratios.
- Figures: (a) iterations vs κ (log-log) for each method; (b) error vs iteration for κ = 1e4.

---

## 4. Experiments on the heat-conduction network

Default configuration: m = 10, η0 = 1, strong Wolfe, ε = 1e-6, max_nfev = 20 000, float64.

### E02: GD learning-rate sweep (§3, §5)
Final train/val loss after 20 000 nfev for each α, over 5 seeds. Find the divergence threshold α_crit and relate
it to the stability limit α < 2/λ_max(∇²L). Estimate λ_max with power iteration on Hessian-vector products
(`torch.autograd.functional.hvp`). This is an analytical stability result that you can show matches the data.

### E03: Main reference runs (§6)
L-BFGS and the best GD, seed 0. Outputs: loss and ‖g‖ vs nfev; T̂(x,t) surface; |T̂ − T| error map on the test
grid; profiles T(x) at t = 0, 100, 300, 600 s against the exact solution.

### E04 & E05: Two required numerical-parameter studies (§3)
- **Memory m ∈ {1, 3, 5, 10, 20}** (m = 1 is close to a scaled memoryless method and makes a useful extreme).
- **Initial step η0 ∈ {0.25, 1, 4}**.
- For each: 10 seeds. Report nfev to reach train loss ≤ 1e-5 (scaled), final test RMSE/max error (°C), wall time,
  time per iteration, memory 2mn floats, skipped updates, line-search evaluations per iteration.
- Expected (state as hypotheses, then confirm or refute): gains level off around m ≈ 5–10; η0 = 1 is accepted
  most often because of the γ scaling, so it needs the fewest line-search evaluations; η0 = 4 causes extra
  backtracking; η0 = 0.25 needs expansion steps.
- Optional 2-D heatmap m × η0 (median nfev).

### E06: Convergence and refinement study (§4)
1. **Tolerance refinement**: ε ∈ {1e-2, 1e-3, …, 1e-8}. Plot test RMSE (°C) and train loss vs ε. Expect a
   **plateau**: below some ε, the test error is limited by approximation and generalisation error, not by the
   optimiser. This split (optimisation error vs model error) is the main interpretive result for the stopping rule.
2. **Rate estimate**: on the last third of a run, fit log f_k vs k (linear rate) and compute the ratios
   ‖g_{k+1}‖/‖g_k‖. Compare with the theory: R-linear convergence near a strongly convex minimiser (Liu & Nocedal 1989).
3. **Model refinement (physical accuracy)**: N ∈ {125, 250, 500, 1000, 4000} and width ∈ {8, 16, 32}. Test error
   vs N and width. This shows which error source dominates.
4. **Check the theoretical conditions**: L is C^∞ (tanh) and bounded below (≥ 0), and ∇L is Lipschitz on the
   level set. Zoutendijk's theorem then gives liminf ‖g_k‖ = 0 **if cos θ_k stays bounded away from 0**. Log
   cos θ_k = −gᵀp/(‖g‖‖p‖) and show its minimum over the run. Also log γ_k and the safeguard ratio
   sᵀy/(‖s‖‖y‖). This is the "assess whether the conditions are satisfied" item.

### E07: Stability and sensitivity (§4)
Definition for the report: the method is *numerically stable* when (i) the loss decreases monotonically
(Armijo guarantees this), (ii) H_k stays symmetric positive definite (guaranteed by sᵀy > 0), and (iii) small
changes to numerical parameters or rounding produce small changes in the result.
- **Seeds**: 20 initialisations × {GD, L-BFGS}. Plot the spread of final test error and nfev (box plots). Count
  how many runs fall into poor local minima (test RMSE > 1 °C).
- **Data noise** σ ∈ {0, 0.1, 0.5, 1, 2} °C added to training temperatures. Test error against clean truth vs σ,
  for both methods trained to convergence.
  **Key argument**: if GD (run to convergence) and L-BFGS end at the same error for each σ, the error growth is
  *model/data sensitivity* (inherent to least squares), not *numerical instability*. If they differ, the optimiser
  is responsible. Compare the error with the noise level σ·√(p/N) expected for p effective parameters.
- **Precision**: float32 vs float64 at the same seeds. Find the smallest ε reachable in float32 (line-search
  failures once the loss changes fall below ~ε_mach·|f|). This shows the limit set by machine precision.

### E08: Challenging and failure cases (§4, required)
1. **No line search, fixed η ∈ {1, 4}** (proposal's failure case). Show loss blow-up or oscillation, record the
   iterations where sᵀy ≤ 0 or gᵀp ≥ 0, and explain why: without the Wolfe curvature condition, sᵀy > 0 is not
   guaranteed, H becomes indefinite, and the step is not a descent direction.
2. **Armijo line search with the curvature safeguard turned off**: count non-positive sᵀy pairs that enter memory
   and the resulting non-descent directions. Turning the safeguard back on fixes this, which justifies each piece
   of the method.
3. **Unscaled inputs** (raw x in m, t in s): ill-conditioning. GD stalls and L-BFGS slows down. Estimate the
   Hessian condition number (Lanczos or the dense BFGS matrix) with and without scaling.
4. **Mini-batch L-BFGS** (batch 64): noisy y_k gives poor curvature pairs. The optimiser stalls or becomes
   unstable while mini-batch SGD still makes progress. This marks where L-BFGS's advantage ends (large data sets).

### E09: Comparative evaluation (§5)
Methods: GD (best α), GD+Armijo, our L-BFGS, plus scipy L-BFGS-B and torch LBFGS as references, and optionally Adam.
- **Equal accuracy**: nfev and wall time to reach train loss targets {1e-3, 1e-4, 1e-5} and test RMSE targets
  {1, 0.5, 0.1} °C. Use ∞ or "not reached" when the budget runs out, and report the success rate across seeds.
- **Equal budget**: test RMSE / max error after nfev ∈ {500, 2000, 20 000}.
- **Per-iteration cost breakdown**: time spent in forward/backward vs two-loop (O(mn), negligible here) vs line
  search. Explain *when* L-BFGS is worth it: full-batch, smooth, small to medium n, high-accuracy targets. It is
  not worth it for stochastic/mini-batch training or very cheap, low-accuracy fits.
- Main table: method | nfev to 1e-5 | time (s) | test RMSE (°C) | max err (°C) | success rate.

### E10: Physical interpretation and validation (§6)
- **Cooling time** of the centre to 30 °C: root-find on t ↦ T̂(L/2, t) − 30 (bisection or Brent, our own code)
  vs exact 453.9 s. Report the error in seconds for each method.
- **Boundary and initial conditions**: max |T̂(0,t) − 20|, |T̂(L,t) − 20| and |T̂(x,0) − T₀(x)|. These are learned
  from data, not enforced, so expect larger errors there and say so.
- **PDE residual** r = ∂T̂/∂t − D ∂²T̂/∂x² via autograd on the grid. The network was not trained on the PDE, so
  this is an independent physics check (in °C/s, compared with the typical |∂T/∂t|).
- **Decay rate**: fit ln(T̂(L/2,t) − 20) vs t. The slope should be −Dπ²/L² ≈ −3.95e-3 s⁻¹.
- **Symmetry**: T̂(x,t) vs T̂(L−x,t).
- Does numerical uncertainty change the conclusions? Compare the spread across seeds and ε with the differences
  between methods.

---

## 5. Figures and tables checklist (aim for about 10 figures and 3 tables in 8–12 pages)

1. Flowchart of L-BFGS with line search and safeguards (§2)
2. Quadratic: iterations vs κ, theory overlay (E01)
3. GD learning-rate sweep with the 2/λ_max line (E02)
4. Loss & ‖g‖ vs nfev, GD vs L-BFGS (E03/E09)
5. Exact vs predicted surface + error map (E03)
6. Memory sweep (E04) · 7. η0 sweep (E05)
8. Test error vs ε (plateau) (E06)
9. Seed box plots + noise sensitivity (E07)
10. Failure case: fixed step divergence and sᵀy trace (E08)
11. Temperature profiles and cooling-time result (E10)

Tables: (T1) physical vs numerical parameters with values and units; (T2) verification test results;
(T3) main comparison (E09).

---

## 6. Report outline (map to the 6 grading sections)

1. **Problem & model** (1–1.5 pp): heat equation, assumptions, parameters with units, exact solution, sampling,
   learning problem, why it is hard (non-convex, ill-conditioned).
2. **Method** (2 pp): quasi-Newton idea, secant equation, BFGS update, why limited memory, two-loop derivation
   sketch, Wolfe conditions, pseudocode/flowchart, theory (Zoutendijk; Liu–Nocedal R-linear convergence;
   O(mn) cost and memory), limitations.
3. **Parametrisation & implementation** (1.5 pp): table T1, defaults and why, E04/E05 results.
4. **Convergence, stability, error** (2.5 pp): verification (E01, tests), E06, E07, E08 with failure mechanisms.
5. **Comparison** (1.5 pp): E02 + E09, when L-BFGS helps and what it costs.
6. **Interpretation** (1.5 pp): E10, answer both questions, limitations of model and method.
Appendices: extra plots, full hyper-parameter tables, reproduction instructions.

---

## 7. Phases and split of work

| Phase | Content | Owner (suggested) | Effort |
|---|---|---|---|
| P1 | Repository, config, `heat.py`, `model.py` objective + gradcheck | Hamza | 0.5 day |
| P2 | Line searches, L-BFGS, dense BFGS, unit tests, E01 | Yasser | 1.5 days |
| P3 | GD baselines, E02, logging/plot utilities | Hamza | 1 day |
| P4 | E03–E06 (parameter and convergence studies) | Yasser | 1.5 days |
| P5 | E07–E08 (stability, failures) | Hamza | 1.5 days |
| P6 | E09–E10 (comparison, physics) | both | 1 day |
| P7 | Report writing (each writes the sections of their phases, then cross-edits) | both | 2–3 days |
| P8 | Slides (10 min, about 10 slides) + defence rehearsal | both | 1 day |

**Defence preparation**: each member must be able to explain the other's parts, so pair-review every pull
request. Practice questions: *Why does sᵀy > 0 keep H positive definite? Why c2 = 0.9 rather than 0.1? What does
the two-loop compute, and at what cost? Why is m = 10 enough? Why is the GD baseline fair? How do you know an error
is model sensitivity rather than instability? What happens with mini-batches?*

### Slides (10 min)
1 Problem & question · 2 Heat model & data · 3 Why the optimiser matters (conditioning) · 4 L-BFGS idea + two-loop
· 5 Line search & safeguards · 6 Verification (quadratic) · 7 Parameter studies (m, η0) · 8 Comparison vs GD
· 9 Stability & failure case · 10 Physics check & conclusions.

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Strong Wolfe `zoom` has bugs (the most common cause of failure) | Write `test_wolfe` first; compare nfev with scipy on Rosenbrock. |
| GD looks artificially bad | Use the full learning-rate sweep, GD+Armijo, and an equal-nfev comparison; report the best GD. |
| Results depend on the seed | Use 10–20 seeds and report median/IQR, never a single run. |
| The loss reaches its floor quickly, so differences look small | Use stricter targets (1e-5) and a larger N or width to separate the methods. |
| Wall-time noise | Use single-thread torch, repeat timings 3×, and treat nfev as the primary metric. |
| Too many experiments for the time left | Must-have: E01, E02, E03, E04, E05, E06(1), E07(seeds, noise), E08(1), E09, E10(cooling time). The rest is optional. |
