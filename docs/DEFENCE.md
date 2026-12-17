# Presentation script and defence preparation

Slides: `report/slides.pdf` (13 slides, 10 minutes). Report: `report/report.pdf`.
Both are rebuilt with `uv run python report/build.py`.

Every member must be able to explain the method and defend the numerical choices, so **both of you should
rehearse every slide**, not only your own half. The split below is a suggestion.

## Talk script (about 45 s per slide)

| # | Slide | Speaker | Key sentence to land |
|---|---|---|---|
| 1 | Title | Yasser | "We built our own L-BFGS and tested when it beats gradient descent." |
| 2 | Motivation and question | Yasser | A surrogate must be trained; the optimiser decides cost and accuracy. Exact answer: 453.86 s. |
| 3 | Model and data | Yasser | Exact solution = ground truth; network with 337 parameters; tanh because L-BFGS needs smoothness. |
| 4 | Why training is hard | Yasser | Ill-conditioned (GD crawls), non-convex (uphill steps possible), flat valleys (weights not unique). |
| 5 | L-BFGS idea | Yasser | Secant pairs give curvature; two-loop costs 4mn, not n². |
| 6 | Safeguards and proofs | Hamza | Wolfe ⇒ sᵀy > 0 ⇒ H stays SPD ⇒ always downhill. Only a stationary point is guaranteed. |
| 7 | Verification | Hamza | Matches explicit BFGS to 1e-10; GD ∝ κ, L-BFGS ∝ √κ; same cost as SciPy and PyTorch. |
| 8 | Numerical parameters | Hamza | m = 10, η0 = 1; GD diverges exactly where 2/λ_max predicts. |
| 9 | Convergence and stopping | Hamza | ε = 1e-6 is where tightening stops paying; slow tail explained by flat valley. |
| 10 | Comparison | Yasser | 610 vs never (GD) vs 13 429 (Adam) evaluations to 0.1 °C; curvature, not step control. |
| 11 | Stability | Hamza | Two independent L-BFGS codes agree under noise ⇒ model sensitivity, not instability. |
| 12 | Where it breaks | Hamza | Each safeguard removed produces the failure the theory predicts. |
| 13 | Answer and conclusions | Yasser | 453.64 s vs exact 453.86 s; when to use L-BFGS and when not. |

13 slides in 10 minutes is about 45 s each. If a rehearsal runs long, shorten slide 7 (verification) or
slide 9 (convergence) to one sentence each.

## Likely questions and short answers

**Method**

- *What does the two-loop recursion compute?* The product H_k g_k, where H_k is the BFGS inverse-Hessian
  approximation built from the last m pairs starting from γI. It never forms the matrix: 4mn operations,
  2mn memory. Our test checks it against the explicit matrix of the BFGS formula to 1e-10.
- *Why γ = sᵀy / yᵀy?* It is a Rayleigh-quotient estimate of the inverse curvature along the latest step,
  so the step has the right length and η = 1 is usually accepted (E05: 1.1 line-search evaluations per
  iteration).
- *Why must sᵀy > 0?* Proposition 2: it keeps H positive definite, so p = −Hg is a descent direction. The
  Wolfe curvature condition guarantees it (Proposition 1); our safeguard skips the pair if it ever fails.
- *Why c2 = 0.9 and not 0.1?* 0.9 is the standard quasi-Newton value: a loose curvature condition accepts the
  natural step η = 1 most of the time. 0.1 is used for conjugate gradients, where a near-exact line search
  matters. A downside is visible in E05: η0 = 0.25 is also accepted, so short steps slip through.
- *Is convergence guaranteed?* To a stationary point, by Zoutendijk's theorem, if cos θ stays away from 0
  (we measured min 8e-4, always positive). The R-linear rate needs uniform convexity, which our loss does not
  have.
- *Why is the end of the run slow?* The Hessian at the solution has near-zero and slightly negative
  eigenvalues (flat valley; the network is over-parameterised), so the minimiser is not isolated.

**Numerical choices**

- *Why m = 10?* Accuracy saturates at m = 10 (0.012 °C for m = 10 and 20). Larger m only speeds up the early
  phase and doubles memory.
- *Why ε = 1e-6?* Error falls about 3× per decade of ε down to 1e-6. Tighter needs over 10 000 iterations
  for 0.012 → 0.007 °C.
- *Why gradient evaluations as the cost unit?* Hardware-independent, and dominant: one forward and backward
  pass over 1 000 points is much costlier than the O(mn) two-loop. We also report wall time.
- *Is the GD baseline fair?* We swept 11 step sizes and used the best stable one (α = 0.1). We also gave GD
  the same Armijo line search. Neither reaches 0.1 °C in 20 000 evaluations.
- *Why float64?* In float32 the line search can no longer see decreases below about 1e-7·|f|: all runs stop
  at about 0.024 °C (E07).
- *Why scale the inputs?* Raw t is about 1 000× larger than x. λ_max goes from 5.4 to 162 and L-BFGS only
  reaches 5.2 °C (E08).

**Results and validity**

- *How do you know your L-BFGS is correct?* Unit tests against the explicit BFGS matrix and finite
  differences; quadratic with a known minimiser; same evaluation counts as SciPy and PyTorch (333 / 329 /
  327).
- *Numerical instability or model sensitivity?* Under data noise, our L-BFGS and SciPy's (independent
  Fortran code) degrade the same way and stay below σ√(p/N). An algorithmic instability would not be
  reproduced by a different code.
- *Different weights from a 1e-12 perturbation: isn't that unstable?* The weights are not unique (flat
  valleys and symmetries), but the predicted temperature changes by only 0.03 °C. The quantity of interest
  is stable.
- *Why does Adam take so long?* It is a first-order method with a fixed learning rate (1e-3); it is designed
  for noisy mini-batch gradients, where L-BFGS fails.
- *When would you not use L-BFGS?* Mini-batch / large data (fails after 8 epochs in E08), badly scaled
  problems, or when a rough answer is enough.
- *Limitations of the surrogate?* Trained on an idealised exact solution, no experimental data, no
  extrapolation beyond 600 s (4 °C error for L-BFGS, 25 °C for GD). A physics-informed loss could fix that but
  is out of scope.
