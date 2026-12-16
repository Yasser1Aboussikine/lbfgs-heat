// Technical report. Build with:  uv run python report/build.py
#set document(title: "L-BFGS for Neural Network Training", author: ("Yasser Aboussikine", "Hamza Ifleh"))
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.2cm), numbering: "1")
#set text(font: ("Libertinus Serif", "New Computer Modern"), size: 10.5pt)
#set par(justify: true, leading: 0.6em)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show heading.where(level: 1): it => block(above: 1.2em, below: 0.7em, it)
#show figure.caption: set text(size: 9pt)
#show table: set text(size: 9pt)
#set table(stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none }, inset: (x: 5pt, y: 3pt))
#show figure.where(kind: table): set figure.caption(position: top)

#let fig(path, caption, width: 100%) = figure(image("../figures/" + path, width: width), caption: caption)

#align(center)[
  #text(size: 16pt, weight: "bold")[Numerical Investigation of L-BFGS for Neural Network Training:\ Convergence, Stability, and Computational Efficiency]
  #v(0.4em)
  Yasser Aboussikine #h(1em) Hamza Ifleh \
  EGR 4333: Numerical Methods for Engineers, Al Akhawayn University, December 2026
]

#v(0.6em)
#block(inset: (x: 1.5em))[
  *Abstract.* We train a small neural network to reproduce the temperature field of a cooling metal rod and
  study how the optimiser affects the result. We implement limited-memory BFGS (L-BFGS) ourselves, including
  the two-loop recursion, a strong Wolfe line search, a curvature safeguard and stopping rules, and compare it
  with gradient descent (GD). The implementation is verified against explicit BFGS matrices, finite differences
  and two independent L-BFGS codes. On the heat-conduction problem L-BFGS reaches a test error of 0.1 °C in
  about 600 gradient evaluations, whereas GD with its best stable step size is still at 0.62 °C after 20 000.
  The trained surrogate predicts the time for the rod centre to cool to 30 °C within 0.2 s of the exact
  453.9 s. We also show where the method stops working: without a line search, with negative-curvature
  updates, with badly scaled inputs, in single precision and with mini-batch gradients.
]

= Problem definition and mathematical model

== The engineering question
A metal rod of length $L = 0.5$ m starts with a hot sinusoidal temperature profile and cools through its
ends, which are held at 20 °C. We want a fast, smooth surrogate $hat(T)(x, t; theta)$ of its temperature that
can answer questions such as _when does the centre of the rod fall to 30 °C?_ The surrogate is a neural
network, so the engineering question becomes a numerical one: *can L-BFGS train the network more efficiently
and reliably than gradient descent, and how do its numerical parameters affect convergence, stability and
accuracy?*

== Governing equation and data
Assuming one-dimensional conduction, constant diffusivity and no internal heat generation, the temperature
satisfies
$ (partial T)/(partial t) = D (partial^2 T)/(partial x^2), quad T(0, t) = T(L, t) = 20 "°C", quad T(x, 0) = 20 + 60 sin(pi x / L), $
with $D = 10^(-4)$ m²/s (a metal such as aluminium is of this order). The exact solution is a single
decaying Fourier mode,
$ T(x, t) = 20 + 60 sin(pi x / L) e^(-t \/ tau), quad tau = L^2 / (D pi^2) approx 253 "s". $ <eq:exact>
We simulate $t in [0, 600]$ s, about $2.4 tau$, during which the centre cools from 80 °C to 25.6 °C.
The centre reaches 30 °C at $t^* = tau ln 6 = 453.86$ s. Data come from @eq:exact: $N = 1000$ training
points sampled uniformly in $[0, L] times [0, 600]$, 200 validation points, and a 101 × 61 test grid
($Delta x = 5$ mm, $Delta t = 10$ s).

== Learning problem
A fully connected network $2 -> 16 -> 16 -> 1$ with tanh activations maps $(x, t)$ to $hat(T)$. It has
$n = 337$ weights and biases, collected in $theta$. Inputs are scaled to $[-1, 1]$ and the target to
$tilde(T) = (T - 20)\/60 in [0, 1]$. Training minimises the mean squared error
$ cal(L)(theta) = 1/N sum_(i=1)^N (hat(tilde(T))(x_i, t_i; theta) - tilde(T)_i)^2. $
All errors are reported in °C after undoing the scaling.

== Numerical challenges
$cal(L)$ is smooth ($C^infinity$, because tanh is) and bounded below by 0, but it is non-convex and badly
conditioned. At the initial weights the Hessian has 145 negative eigenvalues and largest eigenvalue
$lambda_max = 5.45$. At a trained solution its positive eigenvalues span more than eleven orders of
magnitude ($4.5 times 10^(-11)$ to 42). Gradient descent's speed is governed by this conditioning, which
motivates a method that uses curvature information without forming the $337 times 337$ Hessian.

= The method: limited-memory BFGS

== Quasi-Newton idea
Newton's method takes the step $p_k = -nabla^2 cal(L)(theta_k)^(-1) g_k$, where $g_k = nabla cal(L)(theta_k)$.
Quasi-Newton methods replace the inverse Hessian with an approximation $H_k$ built from gradient differences.
After a step, $s_k = theta_(k+1) - theta_k$ and $y_k = g_(k+1) - g_k$ satisfy
$y_k approx nabla^2 cal(L) s_k$. The BFGS update chooses $H_(k+1)$ closest to $H_k$ that satisfies the
_secant equation_ $H_(k+1) y_k = s_k$ @nocedal:
$ H_(k+1) = V_k^top H_k V_k + rho_k s_k s_k^top, quad V_k = I - rho_k y_k s_k^top, quad rho_k = 1 / (y_k^top s_k). $ <eq:bfgs>
Storing $H_k$ costs $n^2$ numbers. L-BFGS @liu instead keeps only the last $m$ pairs $(s_i, y_i)$ and
applies @eq:bfgs implicitly, starting each time from $H_k^0 = gamma_k I$ with
$gamma_k = s_(k-1)^top y_(k-1) \/ y_(k-1)^top y_(k-1)$. The product $H_k g_k$ is computed by the *two-loop
recursion* in $4 m n$ operations and $2 m n$ memory.

== Algorithm
#figure(
  block(width: 100%, inset: 8pt, stroke: 0.5pt, radius: 2pt, align(left, text(size: 9pt, raw(
"Input: θ0, memory m, initial step η0, tolerance ε, budget
f, g ← L(θ0), ∇L(θ0);  S, Y ← empty lists of length ≤ m
for k = 0, 1, 2, ...
    if ‖g‖₂ < ε: stop (converged)          also stop on stall, budget or line-search failure
    # two-loop recursion: r = H g
    q ← g
    for i = newest ... oldest:   ρi ← 1/(yiᵀsi);  αi ← ρi siᵀq;  q ← q − αi yi
    r ← γ q,   γ = sᵀy / yᵀy of the newest pair (γ = 1 if memory is empty)
    for i = oldest ... newest:   β ← ρi yiᵀr;  r ← r + (αi − β) si
    p ← −r
    if gᵀp ≥ 0: clear memory, p ← −g       restart: never step uphill
    η ← strong Wolfe line search along p, first trial η0 (η0 / max(1,‖g‖) if memory empty)
    s ← η p;  y ← ∇L(θ + s) − g;  θ ← θ + s
    if sᵀy > 1e-10 ‖s‖‖y‖: append (s, y), dropping the oldest pair if more than m   curvature safeguard",
    lang: none)))),
  caption: [L-BFGS as implemented in `lbfgs.py`. Everything except the network and its gradient is our own code.],
) <alg>

The line search finds a step satisfying the *strong Wolfe conditions* (Nocedal & Wright, Alg. 3.5–3.6):
$ cal(L)(theta_k + eta p_k) <= cal(L)(theta_k) + c_1 eta g_k^top p_k, quad abs(nabla cal(L)(theta_k + eta p_k)^top p_k) <= c_2 abs(g_k^top p_k), $ <eq:wolfe>
with $c_1 = 10^(-4)$ and $c_2 = 0.9$. A bracketing phase doubles the trial step until an acceptable interval
is found. A `zoom` phase then shrinks it using a safeguarded cubic interpolant. The gradient at the accepted
point is reused, so an iteration that accepts its first trial step costs exactly one gradient evaluation.
PyTorch supplies only the network and automatic differentiation. `torch.optim` is never used by our solvers.

== Properties we rely on, with proofs
*Proposition 1 (the Wolfe curvature condition gives $s_k^top y_k > 0$).* If $p_k$ is a descent direction
($g_k^top p_k < 0$) and $eta$ satisfies @eq:wolfe with $c_2 < 1$, then
$y_k^top s_k = eta (g_(k+1) - g_k)^top p_k >= eta (c_2 - 1) g_k^top p_k > 0$. #h(1fr) $square$

*Proposition 2 (the update keeps $H$ positive definite).* If $H_k$ is symmetric positive definite and
$s_k^top y_k > 0$, then so is $H_(k+1)$ in @eq:bfgs. _Proof._ For $z != 0$,
$z^top H_(k+1) z = (V_k z)^top H_k (V_k z) + rho_k (s_k^top z)^2 >= 0$. If $s_k^top z = 0$, then
$V_k z = z - rho_k y_k (s_k^top z) = z != 0$, so the first term is strictly positive. Otherwise the second term
is. #h(1fr) $square$

Applied $m$ times from $gamma_k I$ with $gamma_k > 0$, the propositions give an SPD $H_k$. So
$p_k = -H_k g_k$ is always a descent direction, and the restart in @alg should never trigger. Our curvature
safeguard enforces $s^top y > 0$ even when a weaker line search (Armijo backtracking) is used.

*Convergence theory.* If $cal(L)$ is bounded below and $nabla cal(L)$ is Lipschitz on a neighbourhood of the
initial level set, Zoutendijk's theorem gives $sum_k cos^2 theta_k norm(g_k)^2 < infinity$ for any Wolfe
line-search method, where $cos theta_k = -g_k^top p_k \/ (norm(g_k) norm(p_k))$ @nocedal. Hence
$norm(g_k) -> 0$ whenever $cos theta_k$ stays bounded away from zero. For L-BFGS this holds if the
eigenvalues of $H_k$ stay bounded, which the curvature safeguard and the finite memory encourage but do not
prove for non-convex $cal(L)$. For twice-differentiable, _uniformly convex_ functions, L-BFGS converges
R-linearly @liu. Our loss is not convex, so *only convergence to a stationary point can be expected.* We
check the assumptions numerically in @sec:conv.

*Why L-BFGS suits this problem.* The loss is smooth and the gradient is exact (full batch), so curvature
pairs are meaningful. $n = 337$ is small enough that the $O(m n)$ overhead is negligible next to a
forward and backward pass over 1 000 points. *Limitations:* L-BFGS needs exact, deterministic gradients
(@sec:failures shows it breaks with mini-batches). It needs a line search to be robust. It can only promise
a stationary point. Its theory gives no rate for non-convex problems.

= Parametrisation and implementation

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, left, left),
    table.header[*Parameter*][*Value*][*Role / justification*],
    table.cell(colspan: 3)[_Physical parameters (define the model)_],
    [Rod length $L$], [0.5 m], [given],
    [Diffusivity $D$], [$10^(-4)$ m²/s], [metal-like; sets $tau = 253$ s],
    [Boundary, initial temperatures], [20 °C, $20 + 60 sin(pi x\/L)$ °C], [given],
    [Simulated duration], [600 s], [$approx 2.4 tau$: whole transient, no long flat tail],
    table.cell(colspan: 3)[_Numerical parameters (control the solution procedure)_],
    [Memory $m$], [10], [studied: ${1, 3, 5, 10, 20}$ (@fig:memory)],
    [Initial step $eta_0$], [1], [studied: ${0.25, 1, 4}$; natural step because of $gamma_k$],
    [Gradient tolerance $epsilon$], [$10^(-6)$], [studied: $10^(-2) ... 10^(-8)$ (@fig:conv)],
    [Wolfe constants $c_1, c_2$], [$10^(-4)$, 0.9], [standard quasi-Newton values @nocedal],
    [Budget], [20 000 gradient evaluations], [same for every method],
    [Precision], [float64], [float32 studied as a failure case],
    [Training points $N$, width], [1 000, 16], [studied: $N in {125, ..., 4000}$, width ${8, 16, 32}$],
    [GD step $alpha$], [0.1], [best of an 11-value sweep (@fig:gd)],
  ),
  caption: [Physical and numerical parameters.],
) <tab:params>

The code is a Python package managed with `uv` (`src/lbfgs_heat`), with one script per experiment. Every
optimiser logs, per iteration, the loss, $norm(g)$, the cumulative number of gradient evaluations, the step,
$s^top y$ and $cos theta_k$. *The cost unit is one gradient evaluation*: one forward and backward pass over the
training set. It is hardware-independent and comparable across methods. Wall time is reported too. All runs
use 10 or 20 random seeds (each seed changes both the training points and the initial weights), and we
report medians and interquartile ranges.

== Memory $m$
@fig:memory shows that more memory always lowers the cost to reach a training loss of $10^(-5)$: 1 295, 784,
522, 333 and 230 gradient evaluations for $m = 1, 3, 5, 10, 20$. The final test error stops improving at
$m = 10$ (0.012 °C for both 10 and 20). The line search accepts its first trial step most of the time (about
1.1 evaluations per iteration for every $m$), no pair is ever skipped, and the two-loop cost does not show
up in the time per evaluation. We use $m = 10$: further memory only speeds up the early phase and doubles
storage.

#fig("e04_memory.png", [Memory sweep, 10 seeds. Left: gradient evaluations to reach loss $10^(-5)$. Middle: final test RMSE. Right: training loss of seed 0.]) <fig:memory>

== Initial step $eta_0$
#figure(
  table(
    columns: 5,
    table.header[$eta_0$][evals to loss $10^(-5)$][iterations][line-search evals / iteration][final RMSE (°C)],
    [0.25], [565], [7 119], [1.02], [0.019],
    [*1*], [*333*], [4 469], [1.12], [*0.012*],
    [4], [423], [3 581], [1.77], [0.013],
  ),
  caption: [Initial line-search step, medians over 10 seeds.],
) <tab:eta>

Because $H_k^0 = gamma_k I$ gives the quasi-Newton step approximately the right length, $eta_0 = 1$ is
accepted most of the time and is cheapest (@tab:eta). $eta_0 = 4$ overshoots and needs backtracking
(1.8 evaluations per iteration). $eta_0 = 0.25$ is _also_ accepted immediately, because $c_2 = 0.9$ is a
loose curvature condition, but it takes short steps and needs 60 % more iterations. A step size that is
"safe" is not necessarily efficient.

== Gradient-descent step $alpha$
For a quadratic model, fixed-step GD is stable only if $alpha < 2 \/ lambda_max$. We measured $lambda_max$
by power iteration on Hessian-vector products (checked against a full eigendecomposition). At the initial
weights the bound is $alpha < 0.37$. In the sweep (@fig:gd), all seeds are stable up to $alpha = 0.3$,
3 of 5 diverge at 0.5, and all diverge from 0.7 on, matching the bound. The best stable step, $alpha = 0.1$,
is used as the GD baseline. The right panel shows an interesting effect: for $alpha = 0.2, 0.3, 0.5$ the final
$lambda_max$ equals 9.99, 6.66 and 4.02, i.e. exactly $2\/alpha$. GD drifts to regions whose curvature sits
at its own stability limit, the "edge of stability" @cohen.

#fig("e02_gd_sweep.png", [GD step sweep, 5 seeds, 20 000 evaluations. Left: validation loss (diverged seeds annotated); dotted line: $2\/lambda_max$ at the initial weights. Right: largest Hessian eigenvalue at the end of training against $2\/alpha$.], width: 85%) <fig:gd>

= Convergence, stability and error analysis <sec:conv>

== Verification
Before training any network we checked each component in isolation (19 automated tests). The two-loop
recursion matches the explicit matrix of @eq:bfgs to $10^(-10)$ relative error. Autograd gradients match
central finite differences to $10^(-5)$, and Hessian-vector products to $4 times 10^(-11)$. Every
returned step satisfies @eq:wolfe. From $(-1.2, 1)$ the method reaches the Rosenbrock minimiser $(1, 1)$.

*Quadratic test with known solution.* We minimised $f(z) = 1/2 z^top A z - b^top z$ ($n = 337$), whose
minimiser $z^* = A^(-1) b$ is known, with eigenvalues of $A$ log-spaced in $[1, kappa]$. With the optimal step,
GD contracts the error by $(kappa - 1)\/(kappa + 1)$ per iteration, so it needs $O(kappa)$ iterations. @fig:quad
confirms this: GD needs 74, 659, 5 979 and 68 969 evaluations for $kappa = 10, ..., 10^4$, about 10× per
decade. L-BFGS ($m = 10$) needs 31, 99, 324 and 1 035, about 3.2× per decade, i.e. close to $sqrt(kappa)$,
the rate of conjugate gradients. On the same quadratic with $kappa = 10^3$, SciPy's L-BFGS-B needs 221
iterations against our 241.

#fig("e01_quadratic.png", [Quadratic verification: gradient evaluations to reach $norm(g) < 10^(-6)$ against the condition number.], width: 55%) <fig:quad>

== Convergence study and stopping criterion
We ran L-BFGS with an unreachable tolerance ($10^(-9)$) and read off where each looser $epsilon$ would have
stopped. Since stopping only truncates the run, this is exactly what a run with that tolerance returns.

#figure(
  table(
    columns: 8,
    table.header[$epsilon$][$10^(-2)$][$10^(-3)$][$10^(-4)$][$10^(-5)$][$10^(-6)$][$10^(-7)$][$10^(-8)$],
    [gradient evals], [26], [120], [472], [1 481], [4 795], [—], [—],
    [test RMSE (°C)], [3.29], [0.71], [0.15], [0.047], [0.012], [0.007#super[a]], [0.007#super[a]],
  ),
  caption: [Tolerance refinement, median of 5 seeds. #super[a] Not reached within 10 000 iterations; value at the last iterate.],
) <tab:tol>

@tab:tol and @fig:conv show the test error falling about 3× per decade of $epsilon$. Test and training error
stay together, so there is no overfitting. Below $epsilon = 10^(-6)$ progress becomes very slow: tightening
to $10^(-7)$ is not achieved in 10 000 iterations and improves the error only from 0.012 to 0.007 °C. This
justifies $epsilon = 10^(-6)$, together with a stall rule (relative loss change below $10^(-14)$ for 10
iterations) and the evaluation budget.

*Comparison with theory.* Near the end of the run the loss decreases linearly with ratio
$r approx 0.9993$ per iteration, with $norm(g_(k+1))\/norm(g_k) approx 1$. The Hessian at the solution explains
why. It has 117 slightly negative eigenvalues (as low as $-2.8 times 10^(-6)$) and positive eigenvalues down to
$4.5 times 10^(-11)$. The minimiser lies in a flat, non-isolated valley, a typical feature of
over-parameterised networks. So the uniform-convexity assumption behind the R-linear rate fails, and the slow
tail is what the theory leads us to expect. The Zoutendijk condition is checked directly: $cos theta_k$ stayed
positive at every iteration (minimum $8.4 times 10^(-4)$, median 0.016), and every curvature pair was stored.

*Model refinement.* Varying the data and network size (right panel of @fig:conv), the test error drops from
0.05 °C at $N = 125$ to about 0.012 °C for $N >= 500$ at every width. Beyond that the error is set by the
optimisation tolerance, not by the amount of data or the network size.

#fig("e06_convergence.png", [Left: error against the gradient tolerance. Middle: loss gap and gradient norm along one run. Right: test error against the number of training points for three network widths.]) <fig:conv>

== Stability and sensitivity
We call the method *numerically stable* here if (i) each step decreases the loss (guaranteed by the Armijo
part of @eq:wolfe), (ii) $H_k$ stays SPD (Propositions 1–2), and (iii) small changes to numerical choices or
rounding cause small changes in the answer. We separate this from the *sensitivity of the model*, which any
correct optimiser would show.

*Initialisation.* Over 20 seeds, L-BFGS reaches 0.012 °C (IQR 0.010–0.014). GD reaches 0.62 °C
(IQR 0.60–0.75). No run of either method ended in a poor minimum (above 1 °C).

*Perturbing the start.* Changing $theta_0$ by a relative $10^(-12)$, $10^(-8)$ or $10^(-4)$ changes the final
weights by 11 %, 19 % and 10 %, but the predicted temperature by at most 0.031, 0.068 and 0.047 °C. The
weights are not identifiable (many minimisers fit equally well), but *the temperature field, the quantity of
interest, is stable.*

*Noisy data.* Adding Gaussian noise of standard deviation $sigma$ to the training temperatures raises the
test error (middle of @fig:stab) to 0.024, 0.12, 0.27 and 0.57 °C for $sigma = 0.1, 0.5, 1, 2$ °C. SciPy's
independent L-BFGS-B, run to convergence on the same data, shows the same growth (0.034 to 0.83 °C).
Both stay below $sigma sqrt(p\/N) approx 0.58 sigma$, the error expected when $p = 337$ parameters fit
noise. Since two independent algorithms agree, the growth comes from the least-squares problem, not from
instability of our code. GD's error does not move with $sigma$ because its optimisation error (0.6 °C)
dominates the noise.

*Precision.* With an unreachable tolerance, all 10 float32 runs stop with a failed line search after about
2 500 evaluations at 0.024 °C: below a relative change of about $10^(-7)$, a decrease in $cal(L)$ cannot be
detected. float64 keeps improving to 0.007 °C (right of @fig:stab). Double precision is needed for
high-accuracy targets.

#fig("e07_stability.png", [Left: test error over 20 seeds. Middle: test error against noise in the training data, for our L-BFGS, SciPy's L-BFGS-B and GD. Right: where float32 and float64 runs stop.]) <fig:stab>

== Challenging cases and failure mechanisms <sec:failures>
@fig:fail and @tab:fail collect cases built to break the method.

#figure(
  table(
    columns: (auto, 1fr),
    align: left,
    table.header[*Case*][*Outcome and mechanism*],
    [Fixed step $eta = 4$, no line search], [Diverges (loss $-> infinity$) within about 320 evaluations on every seed: nothing enforces decrease.],
    [Fixed step $eta = 1$, no line search], [Still converges (0.019 °C). The $gamma_k$ scaling makes $eta = 1$ the natural step, so here the line search is a safeguard rather than the main source of progress.],
    [Armijo only, safeguard off (network)], [Identical to the guarded run: $s^top y <= 0$ never occurred on this problem.],
    [Double well $sum z_i^4\/4 - z_i^2\/2$, safeguard off], [Started in the concave region, it stores about 4 pairs with $s^top y < 0$ per run. Each makes $H$ indefinite and $p$ points uphill; the restart rule rescues the run.],
    [Same, safeguard *and* restart off], [Line search fails on all seeds at $f approx -17$ (minimum $-84.25$, $norm(g) approx 4.5$): an uphill direction admits no decrease.],
    [Unscaled inputs ($x$ in m, $t$ in s)], [$lambda_max$ rises from 5.4 to 162. L-BFGS reaches only 5.2 °C (vs 0.012), and GD's best step gives 9.8 °C.],
    [Mini-batch gradients (64 points)], [Line search fails after about 8 epochs at 8.8 °C: $y_k$ mixes curvature with sampling noise. Mini-batch SGD keeps improving (0.68 °C after 1 280 epochs).],
  ),
  caption: [Failure cases (5 seeds each).],
) <tab:fail>

#fig("e08_failures.png", [Left: network training with and without the line search and safeguard. Middle: double-well function, showing the curvature safeguard at work. Right: mini-batch L-BFGS against mini-batch SGD.]) <fig:fail>

= Comparative evaluation

We compare our L-BFGS with GD (best $alpha = 0.1$) and GD with the same Armijo line search. Three
references help interpret the results: SciPy's L-BFGS-B @byrd, PyTorch's LBFGS, and Adam (learning rate
$10^(-3)$) @adam, the usual choice for training networks. All runs start from the same weights with the same
budget.

#figure(
  table(
    columns: 7,
    table.header[*Method*][*evals to loss $10^(-5)$*][*evals to 0.1 °C*][*reached 0.1 °C*][*RMSE after 500 / 2 000 / 20 000 evals (°C)*][*ms / eval*][*time to 0.1 °C*],
    [GD ($alpha = 0.1$)], [—], [—], [0 %], [3.81 / 2.00 / 0.62], [0.50], [—],
    [GD + Armijo], [—], [—], [0 %], [3.62 / 1.90 / 0.74], [0.48], [—],
    [Adam], [7 378], [13 429], [80 %], [3.51 / 1.18 / 0.071], [0.58], [7.7 s],
    [*L-BFGS (ours)*], [*333*], [*610*], [*100 %*], [*0.13 / 0.034 / 0.012*], [0.80], [*0.49 s*],
    [SciPy L-BFGS-B], [329], [585], [100 %], [0.12 / 0.029 / 0.025], [0.70], [0.41 s],
    [PyTorch LBFGS], [327], [601], [100 %], [0.13 / 0.050 / 0.047], [0.75], [0.45 s],
  ),
  caption: [Comparison over 10 seeds (medians). Timings are from separate runs without test-error logging, single thread.],
) <tab:compare>

#fig("e09_comparison.png", [Best training loss and test error so far against gradient evaluations, seed 0.]) <fig:compare>

L-BFGS reaches every accuracy target with one to two orders of magnitude fewer gradient evaluations
(@tab:compare, @fig:compare). Each evaluation costs about 1.6× more (line-search bookkeeping, the two-loop
recursion, Python overhead), but to reach 0.1 °C it still needs 0.49 s against 7.7 s for Adam, and GD never
gets there. *GD with the Armijo line search is no better than tuned GD*, so the gain comes from curvature
information, not from the step-size control. The three L-BFGS codes trace nearly the same curves, which
independently confirms our implementation. PyTorch's version stalls at 0.05 °C after about 1 300
evaluations, while ours keeps improving.

*When is L-BFGS worth its complexity?* When gradients are exact (full batch), the loss is smooth, $n$ is
small to moderate, and an accurate fit is required, as here. It is not worth it for stochastic training on
large data sets (@tab:fail, mini-batch row), or when a rough fit is enough: there the simpler methods are
cheaper per step and robust to noise.

= Interpretation and validation

#fig("e10_physics.png", [Top left: temperature profiles at 0, 100, 300 and 600 s (solid: exact). Top right: centre temperature, including extrapolation beyond the training window. Bottom: absolute error maps on the test grid.], width: 90%) <fig:physics>

#figure(
  table(
    columns: 4,
    table.header[*Check*][*L-BFGS*][*GD*][*Exact / ideal*],
    [Centre reaches 30 °C at], [*453.64 s*], [464.18 s], [453.86 s],
    [Test RMSE / max error], [0.012 / 0.15 °C], [0.62 / 5.3 °C], [0],
    [Max boundary-condition error], [0.15 °C], [5.3 °C], [0],
    [Max initial-condition error], [0.15 °C], [5.3 °C], [0],
    [RMS PDE residual / RMS $partial T\/partial t$], [3.1 %], [41 %], [0],
    [Decay rate of the centre temperature], [$3.948 times 10^(-3)$ s⁻¹], [$3.937 times 10^(-3)$ s⁻¹], [$D pi^2 \/ L^2 = 3.948 times 10^(-3)$ s⁻¹],
    [Max asymmetry $hat(T)(x) - hat(T)(L - x)$], [0.11 °C], [1.6 °C], [0],
    [Max error for $t in [600, 1200]$ s (extrapolation)], [4.0 °C], [25.5 °C], [—],
  ),
  caption: [Physical validation, medians over 10 seeds.],
) <tab:physics>

*Answer to the engineering question.* The L-BFGS surrogate predicts that the centre of the rod cools to
30 °C after *453.6 s*, within 0.2 s (0.05 %) of the exact 453.9 s (@tab:physics). The GD surrogate, trained
with the same budget, is off by 10 s and varies from 449 to 473 s between seeds. Over the 10 seeds the
L-BFGS prediction stays within 453.3–453.9 s, far below any engineering tolerance, so numerical uncertainty
does not affect the conclusion.

*Physical meaning and consistency checks.* The surrogate was trained only on temperature samples, yet it
reproduces the physics. The fitted decay rate of the centre temperature matches $D pi^2\/L^2$ to 0.004 %, the
signature of a single diffusive mode with time constant $tau = 253$ s. The heat-equation residual
$partial hat(T)\/partial t - D partial^2 hat(T)\/partial x^2$, computed by automatic differentiation, is 3 % of
the size of $partial T\/partial t$. The profile is symmetric about the centre to 0.11 °C, as the problem's
symmetry requires. The largest errors sit at the boundaries and at $t = 0$ (bottom of @fig:physics),
because the conditions there are only learned from samples, not imposed.

*Is the optimiser's effect real?* Across 10 seeds the L-BFGS test error ranges over 0.008–0.023 °C and the GD
error over 0.46–0.99 °C. The ranges are twenty times apart and never overlap, and the gap survives noise in
the data (@fig:stab), so the comparison is robust.

*Limitations of the model.* The data come from an exact solution of an idealised problem: 1D, constant
properties, no heat loss through the surface, a single Fourier mode. No experimental data are used. The
surrogate is a fit, not a solver. It does not extrapolate: outside the 600 s window the L-BFGS network errs by
up to 4 °C and the GD network predicts temperatures below the 20 °C boundary (@fig:physics). A
physics-informed loss or hard-coded boundary conditions would address this but are outside our scope.

*Limitations of the numerical approach.* Results are for one small network and one smooth problem, on CPU
in double precision. L-BFGS converges only to a stationary point, slowly at the end because of flat
directions, and it requires exact full-batch gradients. Timings include Python overhead and would change in a
compiled or GPU implementation, while the gradient-evaluation counts would not.

= Conclusion
On a smooth, full-batch training problem, our L-BFGS needs one to two orders of magnitude fewer gradient
evaluations than gradient descent to reach a given accuracy, reliably over seeds and robustly to noisy data.
It produces a surrogate accurate enough to predict the rod's cooling time within 0.2 s. The memory $m = 10$
and initial step $eta_0 = 1$ are the efficient choices, and $epsilon = 10^(-6)$ is where further tightening
stops paying off. The line search and the curvature safeguard are not decoration: removing them leads to
divergence or to uphill steps, exactly as the theory predicts. The method's advantage disappears with
stochastic gradients and badly scaled inputs, and single precision limits its attainable accuracy.

#heading(numbering: none)[References]
#set text(size: 9.5pt)
#bibliography("refs.yml", title: none, style: "ieee")

#pagebreak()
#heading(numbering: none)[Appendix A: Reproducing the results]
The code is in the private repository `lbfgs-heat`. With `uv` installed:
```
uv sync                                          # Python 3.12, numpy, scipy, torch, matplotlib, pandas
uv run pytest                                    # 19 verification tests
uv run python experiments/e01_quadratic.py       # one script per experiment, E01 ... E10
uv run python report/build.py                    # this report and the slides
```
Each script writes CSV files to `results/` and a figure to `figures/`. The findings are summarised by
section in `docs/RESULTS.md`. Run E02 before E03–E10: it chooses the GD step that they use.

#heading(numbering: none)[Appendix B: Additional figure]
#fig("e03_convergence.png", [Reference runs (seed 0): training loss and test error against gradient evaluations for L-BFGS and the tuned GD.], width: 85%)
