# Presentation script and defence preparation

Slides: `report/slides.pdf` (25 slides, 10 minutes). Report: `report/report.pdf`.
Both are rebuilt with `uv run python report/build.py`.

Every member must be able to explain the method and defend the numerical choices, so **both of you should
rehearse every slide**, not only your own half. The split below is a suggestion.

## Talk script

25 slides in 10 minutes is only 24 s per slide on average. Spend about 40 s on the slides marked **key** and
10 s on the ones marked *quick* (say one sentence and move on). If the talk runs long, skip slides 14 and 21.

| # | Slide | Speaker | Key sentence to land | Pace |
|---|---|---|---|---|
| 1 | Title | Yasser | "How do you train a network well? We built L-BFGS to find out." | *quick* |
| 2 | The rod problem | Yasser | Hot rod, cold ends. When does the centre reach 30 °C? Exact answer: 453.86 s. |  |
| 3 | Motivation | Yasser | Real parts have no formula. We use a rod that does, so we can measure every error. |  |
| 4 | The network | Yasser | 337 weights in one vector θ. Each neuron: weighted sum plus bias, then tanh, because curvature needs a smooth function. |  |
| 5 | Training | Yasser | The loss is a landscape with 337 directions. Training = finding the lowest point. |  |
| 6 | Backpropagation | Yasser | Chain rule from the end back to the start: one pass gives all 337 slopes. |  |
| 7 | Gradient descent | Yasser | Step against the slope: (1, 1) → (1.3, 1.5), loss 2.5 → 0.265. |  |
| 8 | Where GD fails | Yasser | Same method: 8 steps in a round valley, 204 in a narrow one. One α cannot suit both directions. | **key** |
| 9 | Curvature | Yasser | Eigenvalues = curvature along the natural directions. Their ratio κ says how narrow the valley is. |  |
| 10 | Newton | Yasser | Fit a parabola, jump to its bottom: p = −A⁻¹g. On our example: one step, loss exactly 0. | **key** |
| 11 | Limits of Newton | Hamza | n² derivatives, n³ solve, and it can stop at a saddle. |  |
| 12 | Quasi-Newton idea | Hamza | Curvature ≈ change in slope ÷ distance. The secant method in many variables. | **key** |
| 13 | BFGS update | Hamza | Erase what H said about this direction, insert the new measurement. H y = s holds exactly. | **key** |
| 14 | BFGS by hand | Hamza | After 2 pairs, H₂ = A⁻¹ exactly, without ever computing A. |  |
| 15 | Line search | Hamza | Wolfe step ⇒ sᵀy > 0 ⇒ H positive definite ⇒ always downhill. |  |
| 16 | Limits of BFGS | Hamza | H has n² numbers: 8 TB for a million weights. Can we use H without storing it? |  |
| 17 | Unrolling BFGS | Hamza | Put the formula for H₁ inside the one for H₂: H₁ disappears and only the pairs are left. | **key** |
| 18 | L-BFGS: two changes | Hamza | Same formula, but only the last m pairs, and γI in place of H₀. | **key** |
| 19 | Why H is never needed | Hamza | (s sᵀ) g = s (sᵀg): multiply the vectors first and the matrix never appears. | **key** |
| 20 | Two-loop recursion | Hamza | Backward, scale, forward. Same result as the matrix, about 4mn operations. | **key** |
| 21 | L-BFGS by hand | Hamza | Two pairs: backward 2 → 1, scale, forward 1 → 2. Loss 2.5 → 0.101, same step as the full matrix. |  |
| 22 | What we built | Hamza | Our own code, checked against the matrix, SciPy and PyTorch. m = 10. |  |
| 23 | Results | Yasser | 610 evaluations to 0.1 °C; Adam needs 13 429; GD never gets there in 20 000. | **key** |
| 24 | Reliability and failures | Hamza | Needs a line search, scaled inputs and exact gradients. |  |
| 25 | Answer and conclusions | Yasser | 453.64 s against the exact 453.86 s. When to use each method. | **key** |

## The worked example, if they ask you to redo it

Neuron ŷ = w₁x₁ + w₂x₂, samples (1,1) → 3 and (1,2) → 5, start w = (1, 1), minimum w = (1, 2).

- Gradient: average of 2 · error · input. With errors −1 and −2: −1·(1,1) − 2·(1,2) = (−3, −5).
- Hessian A = (1,1)(1,1)ᵀ + (1,2)(1,2)ᵀ = [[2, 3], [3, 5]], eigenvalues 0.146 and 6.854, κ = 47.
- For a quadratic, y = A s exactly. For s = (0.3, 0.5): y = (2.1, 3.4).
- Slide 14 uses the *best* step length η = −gᵀp / (pᵀAp), which is known for a quadratic. On the real network we
  use the Wolfe line search, so H only approximates the inverse Hessian.
- Slide 21 uses two pairs picked for round numbers, not pairs from a real run. They do satisfy y = A s. The matrix
  built from them is H = [[3.2, −2.1], [−2.1, 1.55]], and H g = (0.9, −1.45), the same r as the two loops.
- In loop 2, a is how much of the move s the pair asks for, and b is how much of it is already in r. Adding only
  (a − b) s avoids counting it twice.

## Likely questions and short answers

**Method**

- *What does the two-loop recursion compute?* The product H_k g_k, where H_k is the BFGS inverse-Hessian
  approximation built from the last m pairs starting from γI. It never forms the matrix: 4mn operations,
  2mn memory. Our test checks it against the explicit matrix of the BFGS formula to 1e-10.
- *Is your update the one some videos show, H + ssᵀ/(sᵀy) − H y yᵀ H/(yᵀH y)?* No, that is DFP, an older
  relative of BFGS. Ours is H ← V H Vᵀ + ρ s sᵀ with V = I − ρ s yᵀ. Both satisfy H y = s; BFGS is more robust
  in practice.
- *How fast do they converge?* BFGS can be superlinear under suitable conditions. L-BFGS is generally only linear,
  because it forgets old pairs.
- *How do you get from BFGS to L-BFGS?* Write H₂ = V₂ H₁ V₂ᵀ + ρ₂s₂s₂ᵀ and replace H₁ by V₁ H₀ V₁ᵀ + ρ₁s₁s₁ᵀ. H₁
  disappears, so H₂ depends only on H₀ and the pairs. Then make two changes: keep the last m pairs, and use γI for H₀.
- *How can L-BFGS use H without calculating it?* We only need the vector H g. H is a sum of products of vectors, so
  we multiply in the other order: (s sᵀ) g = s (sᵀg) is one dot product and one scaling.
- *Why not plain BFGS for 337 weights?* It would fit (0.9 MB). We studied L-BFGS because it also works for larger
  networks. We did not run a full-BFGS comparison on the heat problem.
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
