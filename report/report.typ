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

#let fig(path, caption, width: 100%, placement: none) = figure(image("../figures/" + path, width: width), caption: caption, placement: placement)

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

= Motivation

== Why train a neural network on a heat problem?
Engineers evaluate temperature fields all the time: to size a cooling system, to check that a part stays
below a safe temperature, or to decide when a heat-treated piece can be handled. The usual tool is a
numerical solver of the heat equation (finite differences or finite elements). It is accurate but must be
rerun for every question. A *surrogate model* is a cheap formula, fitted once, that returns the temperature at
any point and time almost instantly and can be differentiated exactly. Small neural networks are a popular
choice of surrogate because they can represent smooth fields with few parameters.

*Example: when can a heat-treated shaft be handled?* A factory heat-treats steel shafts and must wait until
they are cool enough to handle. Our rod has an exact solution only because it is idealised in every respect:
1D, constant diffusivity, ends held at exactly 20 °C and a sine-shaped initial profile. A real shaft is 3D,
the conductivity of steel changes with temperature, the surface loses heat by convection and radiation, and
the diameter, starting temperature and fan speed (heat-transfer coefficient $h$) vary from batch to batch.
No formula covers this case; one finite-element run for one set of conditions takes, say, two minutes.
@tab:surrogate shows what typical questions cost with the solver alone (illustrative figures).

#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    table.header[*Question*][*Solver runs*][*Time with solver*],
    [Handling time for today's batch], [1], [2 min],
    [Fastest fan speed that avoids cracking (design optimisation)], [$approx$ 2 000], [$approx$ 3 days],
    [Worst case if diameter and $h$ vary by $plus.minus$10 % (Monte Carlo)], [$approx$ 10 000], [$approx$ 2 weeks],
    [Live handling time for every part on the line], [1 per part], [not feasible],
  ),
  caption: [Cost of engineering questions about a cooling shaft at two minutes per solver run.],
) <tab:surrogate>

With a surrogate, the solver is run once for about 300 combinations of diameter, starting temperature and
$h$ (about 10 hours), and a network $hat(T)(x, y, z, t, d, T_0, h)$, the network of this report with more
inputs, is trained on the results. Every question in @tab:surrogate then costs microseconds, and derivatives
such as the cooling rate $partial T \/ partial t$ come for free. Since each sample costs a solver run, the
optimiser must reach high accuracy from few data. The rod studied here is simple enough to have an exact solution, so in practice it would not need a
surrogate. We use it as a test case where every prediction can be checked, and study the step that is the
same in every real application: training the network.

Fitting the surrogate, called *training*, means choosing its parameters so that it agrees with known
temperatures. This is an *unconstrained nonlinear optimisation problem*, the same family as solving
nonlinear equations with Newton's method in this course. The algorithm used to solve it, the *optimiser*,
decides how much computation the fit costs, how accurate it becomes, and whether it works at all. That is a
numerical-methods question, and it is the subject of this report.

== Why L-BFGS?
The default optimiser for neural networks is *gradient descent* (GD): repeatedly take a small step in the
direction in which the error decreases fastest. It is simple, but it is slow when the error surface is
shaped like a long narrow valley, and it diverges if the step is too large (@sec:challenges explains both
effects). Newton's method avoids these problems by using second derivatives, but it needs the full matrix of
second derivatives (the Hessian), which is expensive to form and to invert. *L-BFGS* sits in between: it
builds an approximation of the inverse Hessian from the last few gradients it has seen, at a cost close to
that of GD. It is widely used for small, smooth scientific fitting problems like ours. It also has known
weaknesses, so it is worth testing carefully rather than assuming it is better.

== What we do
We use a case where the *exact* temperature is known, so that every error can be measured precisely: a
metal rod cooling through its ends. We sample the exact solution, train a small network on the samples, and
compare L-BFGS, which we implement ourselves, with gradient descent. @fig:pipeline shows the workflow. The
study has four objectives:
+ *Implement* L-BFGS correctly (two-loop recursion, line search, safeguards, stopping rules) and *verify* it.
+ *Measure* how its numerical parameters (memory, step size, tolerance) affect cost and accuracy.
+ *Analyse* its convergence and stability, and find the cases where it *fails* and explain why.
+ *Compare* it with gradient descent and *use* the trained surrogate to answer an engineering question:
  _when does the centre of the rod cool to 30 °C?_

#let stage(title, body) = box(width: 100%, height: 5.2em, inset: 5pt, radius: 3pt, stroke: 0.6pt + rgb("#1f5f99"), fill: rgb("#eef4fa"))[
  #set text(size: 8.5pt)
  #set par(justify: false)
  *#title* \ #body
]
#figure(
  grid(
    columns: (1fr, auto, 1fr, auto, 1fr, auto, 1fr, auto, 1fr),
    column-gutter: 3pt,
    align: horizon,
    stage[Step 1: Physics][Heat equation and its exact solution $T(x, t)$],
    $->$,
    stage[Step 2: Data][1 000 samples $(x_i, t_i, T_i)$ of the exact solution],
    $->$,
    stage[Step 3: Model][Network $hat(T)(x, t; theta)$ with 337 parameters $theta$],
    $->$,
    stage[Step 4: Optimiser][Minimise the error $cal(L)(theta)$ with GD or L-BFGS (the studied part)],
    $->$,
    stage[Step 5: Use and check][Predict the 30 °C time; compare with the exact answer],
  ),
  caption: [Workflow of the study. Steps 1–3 define the problem; step 4 is the numerical method under study; step 5 validates the result.],
) <fig:pipeline>

The report follows the six parts required by the project: the problem and model (@sec:problem), the method
(@sec:method), its numerical parameters (@sec:params), convergence, stability and error analysis
(@sec:conv), the comparison with gradient descent (@sec:compare), and the physical interpretation and
validation (@sec:physics).

= Problem definition and mathematical model <sec:problem>

== The physical system
A metal rod of length $L = 0.5$ m is heated so that its temperature rises to 80 °C in the middle and falls
smoothly to 20 °C at the ends. From time $t = 0$ its two ends are held at 20 °C (for example by contact with a
large body at room temperature), and the rod cools by conducting heat towards them. We assume that heat flows
only along the rod (one dimension), that the material properties are constant, and that no heat is generated
or lost through the side surface. Under these assumptions the temperature $T(x, t)$ obeys the *heat
equation*
$ (partial T)/(partial t) = D (partial^2 T)/(partial x^2), quad 0 < x < L, quad 0 < t <= 600 "s". $ <eq:heat>
The left side is the rate at which the temperature changes at a point. The right side says that a point
cools when it is hotter than the average of its neighbours (negative curvature of the profile), and the
*thermal diffusivity* $D$ sets how fast this happens. We take $D = 10^(-4)$ m²/s, the order of magnitude of
aluminium. The boundary and initial conditions are
$ T(0, t) = T(L, t) = 20 "°C", quad T(x, 0) = 20 + 60 sin(pi x \/ L). $

== Exact solution
Because the initial profile is a single sine wave that already satisfies the boundary conditions, separation
of variables gives the exact solution in closed form:
$ T(x, t) = 20 + 60 sin(pi x / L) e^(-t \/ tau), quad tau = L^2 / (D pi^2) approx 253 "s". $ <eq:exact>
The shape of the profile never changes; it only shrinks exponentially with time constant $tau$
(@fig:heat). Over the simulated 600 s ($approx 2.4 tau$) the centre cools from 80 °C to 25.6 °C. Setting
$T(L\/2, t^*) = 30$ °C gives the answer to our engineering question: $t^* = tau ln 6 = 453.86$ s.

We chose a problem with an exact solution on purpose. It is the ground truth against which every
prediction is checked, so any error we measure comes from the network and its training, not from a
reference solver.

#fig("e00_heat_problem.png", [The heat-conduction problem. Left: exact temperature over position and time, with the 1 000 random training points in white. Middle: the profile keeps its shape and decays. Right: the centre temperature and the time at which it reaches 30 °C.], width: 92%) <fig:heat>

== Data
The network learns only from samples of @eq:exact; it never sees the equation itself.
- *Training set:* $N = 1000$ points $(x_i, t_i)$ drawn uniformly at random in $[0, L] times [0, 600]$, with
  their exact temperatures $T_i$. These are used to fit the parameters.
- *Validation set:* 200 other random points, used only to choose the GD step size.
- *Test set:* a regular 101 × 61 grid ($Delta x = 5$ mm, $Delta t = 10$ s), never used in training. All
  reported errors are measured here, so they show how well the network fills the gaps between training
  points.
Each random seed draws a new training set and new initial weights, so repeating runs over seeds tests both
sources of randomness.

== The neural network
@fig:network shows the network. It takes the two numbers $(x, t)$ and returns one temperature. In between
are two *hidden layers* of 16 *neurons* each. A neuron forms a weighted sum of its inputs, adds a constant
(the *bias*) and passes the result through the function $tanh$, which is smooth, S-shaped and bounded in
$(-1, 1)$. Written layer by layer, with $z = (x, t)$ after scaling,
$ h_1 = tanh(W_1 z + b_1), quad h_2 = tanh(W_2 h_1 + b_2), quad hat(tilde(T)) = W_3 h_2 + b_3, $ <eq:mlp>
where $W_1 in RR^(16 times 2)$, $W_2 in RR^(16 times 16)$ and $W_3 in RR^(1 times 16)$ are weight matrices,
$b_1, b_2 in RR^16$ and $b_3 in RR$ are biases, and $tanh$ acts on each entry. Counting entries gives
$48 + 272 + 17 = 337$ numbers. We stack them into one vector $theta in RR^337$: *training means finding the
337 numbers $theta$.* Combining many smooth S-shaped functions lets the network represent smooth fields such
as @eq:exact.

#fig("e00_network.png", [The $2 -> 16 -> 16 -> 1$ network. Every line is one weight; the boxes count the weights and biases of each layer.], width: 56%) <fig:network>

*Design choices.*
- *tanh, not ReLU.* L-BFGS approximates second derivatives, so the loss must be smooth. tanh is infinitely
  differentiable; the popular ReLU has a kink at zero.
- *Scaling.* The raw inputs differ by three orders of magnitude ($x <= 0.5$ m, $t <= 600$ s). We map both
  to $[-1, 1]$ and the temperature to $tilde(T) = (T - 20)\/60 in [0, 1]$, so that all quantities are of
  order one (@sec:challenges explains why this matters). Predictions are converted back with
  $T = 20 + 60 tilde(T)$, and all errors are reported in °C.
- *Size.* With 337 parameters for 1 000 data points the network is large enough to fit the field to
  hundredths of a degree (@sec:conv) and small enough that the full Hessian can be computed to analyse the
  optimisation.
- *Initial weights* are random (Glorot normal), biases start at zero. Every method starts from exactly the
  same $theta_0$ for a given seed.

== The optimisation problem
Training minimises the *mean squared error* between network and data,
$ min_(theta in RR^337) cal(L)(theta) = 1/N sum_(i=1)^N (hat(tilde(T))(x_i, t_i; theta) - tilde(T)_i)^2. $ <eq:loss>
$cal(L)$ is zero only if the network reproduces every training temperature. Both GD and L-BFGS need its
*gradient* $g = nabla cal(L)(theta) in RR^337$: the direction in which the loss increases fastest. It is
computed exactly (to rounding) by *automatic differentiation* (backpropagation): one pass through the network
to evaluate @eq:mlp on all 1 000 points, and one backward pass applying the chain rule. We call this pair of
passes *one gradient evaluation*. It dominates the cost of every method and is our unit of computational
cost.

== Numerical challenges <sec:challenges>
Minimising @eq:loss looks like a standard calculus problem: set $nabla cal(L)(theta) = 0$ and solve. In
practice it is hard, for the reasons below. @fig:challenges illustrates them and @tab:challenges summarises
how we deal with each.

#fig("e00_challenges.png", [Why training is hard. (a) A 2D quadratic valley with curvature 25 times larger in one direction than the other: GD needs 142 steps and zig-zags across the valley; L-BFGS needs 5. (b) All 337 eigenvalues of the Hessian of the network loss, at the initial weights and after training (seed 0). (c) The real loss along the eigenvector of the largest eigenvalue (curved upwards) and of the most negative eigenvalue (curved downwards) at the initial weights.], placement: auto) <fig:challenges>

*1. No formula for the solution, so we iterate.* $nabla cal(L)(theta) = 0$ is a system of 337 nonlinear
equations with no closed-form solution. Every method therefore starts from a guess $theta_0$ and improves it
step by step, $theta_(k+1) = theta_k + eta_k p_k$, where $p_k$ is a search direction and $eta_k$ a step
length. The methods differ in how they choose $p_k$ and $eta_k$.

*2. Curvature, the Hessian and its eigenvalues.* To understand the difficulties we need the *Hessian*
$nabla^2 cal(L)(theta)$, the $337 times 337$ matrix of second derivatives. Near a point $theta$, the loss
behaves like the quadratic $cal(L)(theta + d) approx cal(L)(theta) + g^top d + 1/2 d^top nabla^2 cal(L) d$.
The Hessian is symmetric, so it has 337 real eigenvalues $lambda_i$ with orthogonal eigenvectors $v_i$. Each
$lambda_i$ is the *curvature* of the loss along $v_i$: $lambda_i > 0$ means the loss curves upwards in that
direction (a valley), $lambda_i < 0$ that it curves downwards (a hilltop), and $lambda_i approx 0$ that it is
almost flat. We computed all of them with automatic differentiation (@fig:challenges b).

*3. Ill-conditioning makes gradient descent slow.* The *condition number* $kappa = lambda_max \/ lambda_min$
(over the positive eigenvalues) measures how elongated the valley is. It controls GD as follows.
- In the steepest direction, GD with step $alpha$ multiplies the error by $(1 - alpha lambda_max)$ each step.
  If $alpha > 2\/lambda_max$ this factor is larger than 1 in size and the iteration *diverges*. So the step
  must be small: $alpha < 2\/lambda_max$.
- In the flattest direction the error is multiplied by $(1 - alpha lambda_min)$. With
  $alpha < 2\/lambda_max$ this is at least $1 - 2\/kappa$: progress is tiny when $kappa$ is large.
- So GD needs a number of steps proportional to $kappa$. In @fig:challenges a, with only $kappa = 25$, GD
  bounces between the walls of the valley and needs 142 steps.
For our network the positive eigenvalues range from about 5 down to $10^(-8)$ at the start, and from 38 down
to $10^(-11)$ after training (@fig:challenges b). $kappa$ is astronomically large, so GD makes almost no
progress in the flat directions. A method that rescales the step in every direction by the local curvature,
like Newton's method, removes this dependence on $kappa$; L-BFGS approximates such a method.

*4. Non-convexity: the loss is not a simple bowl.* At the initial weights 145 of the 337 eigenvalues are
negative (@fig:challenges b): along those directions the loss curves downwards. @fig:challenges c shows this
on the real loss: along the top eigenvector it is a valley, along the most negative one it is a hilltop. Three
consequences follow.
- There can be many minima and saddle points; no method can guarantee the best one. The theory of
  @sec:method only guarantees a *stationary point* ($nabla cal(L) = 0$).
- A pure Newton step $-(nabla^2 cal(L))^(-1) g$ can point *uphill* when the Hessian has negative
  eigenvalues. L-BFGS avoids this only if its Hessian approximation stays positive definite, which is why we
  need a line search and a curvature safeguard (@sec:method).
- The convergence-rate theorems for L-BFGS assume a convex function, so they do not apply directly; we check
  the behaviour numerically instead.

*5. Flat directions: many equally good solutions.* After training, many eigenvalues are almost zero (about
120 are tiny and negative, around $-10^(-7)$, and many are tiny and positive). The minimum is therefore not
a single point but a flat valley. One reason is symmetry: swapping two neurons of a hidden layer, together
with their weights, gives exactly the same network, so every solution has more than $10^(26)$ identical copies.
Consequences: (i) the final iterations are slow, because there is almost no slope to follow; (ii) two runs
can end with very different weights but the same temperature field, so *we judge solutions by their
predicted temperatures, never by their weights.*

*6. Scaling of the data.* The eigenvalues depend on the units of the inputs. With unscaled inputs
($t$ up to 600) the largest eigenvalue grows from 5.4 to 162, which worsens $kappa$ and forces GD to take even
smaller steps. This is why we scale the inputs (@sec:failures measures the effect).

*7. Finite precision.* The useful decreases of the loss late in training are tiny compared with its value.
In single precision (float32, about 7 significant digits) they become invisible below a relative change of
about $10^(-7)$, and the line search can no longer tell a better point from a worse one. We therefore
compute in double precision (float64, about 16 digits).

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: left,
    table.header[*Challenge*][*Consequence*][*How this study handles it*],
    [No closed-form solution], [Iterative method needed], [Compare two iterative methods at equal cost],
    [Ill-conditioning ($kappa$ huge)], [GD needs tiny steps, progress $prop 1\/kappa$], [L-BFGS rescales steps with approximate curvature],
    [Step too large], [GD diverges if $alpha > 2\/lambda_max$], [Measure $lambda_max$; line search for L-BFGS],
    [Non-convexity], [Uphill directions; only a stationary point is guaranteed], [Wolfe line search, curvature safeguard, restarts],
    [Flat valleys, symmetries], [Slow final convergence; weights not unique], [Judge by temperatures; tolerance study],
    [Input scaling], [Worse conditioning], [Inputs scaled to $[-1, 1]$; tested without],
    [Rounding], [Progress invisible in float32], [float64; float32 tested as a failure case],
  ),
  caption: [Numerical challenges of the training problem and how we address them.],
) <tab:challenges>

= The method: limited-memory BFGS <sec:method>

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

= Parametrisation and implementation <sec:params>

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

#fig("e04_memory.png", [Memory sweep, 10 seeds. Left: gradient evaluations to reach loss $10^(-5)$. Middle: final test RMSE. Right: training loss of seed 0.], width: 80%, placement: auto) <fig:memory>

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

#fig("e02_gd_sweep.png", [GD step sweep, 5 seeds, 20 000 evaluations. Left: validation loss (diverged seeds annotated); dotted line: $2\/lambda_max$ at the initial weights. Right: largest Hessian eigenvalue at the end of training against $2\/alpha$.], width: 75%) <fig:gd>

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

#fig("e01_quadratic.png", [Quadratic verification: gradient evaluations to reach $norm(g) < 10^(-6)$ against the condition number.], width: 48%) <fig:quad>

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

#fig("e06_convergence.png", [Left: error against the gradient tolerance. Middle: loss gap and gradient norm along one run. Right: test error against the number of training points for three network widths.], width: 84%) <fig:conv>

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

#fig("e07_stability.png", [Left: test error over 20 seeds. Middle: test error against noise in the training data, for our L-BFGS, SciPy's L-BFGS-B and GD. Right: where float32 and float64 runs stop.], width: 84%) <fig:stab>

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

#fig("e08_failures.png", [Left: network training with and without the line search and safeguard. Middle: double-well function, showing the curvature safeguard at work. Right: mini-batch L-BFGS against mini-batch SGD.], width: 80%, placement: auto) <fig:fail>

= Comparative evaluation <sec:compare>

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

#fig("e09_comparison.png", [Best training loss and test error so far against gradient evaluations, seed 0.], width: 70%) <fig:compare>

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

= Interpretation and validation <sec:physics>

#fig("e10_physics.png", [Top left: temperature profiles at 0, 100, 300 and 600 s (solid: exact). Top right: centre temperature, including extrapolation beyond the training window. Bottom: absolute error maps on the test grid.], width: 62%, placement: auto) <fig:physics>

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
The code is public at #link("https://github.com/Yasser1Aboussikine/lbfgs-heat")[github.com/Yasser1Aboussikine/lbfgs-heat]. With `uv` installed:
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
