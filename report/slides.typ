// 10-minute presentation. Build with:  uv run python report/build.py
#set document(title: "L-BFGS for Neural Network Training", author: ("Yasser Aboussikine", "Hamza Ifleh"))
#set page(width: 33.867cm, height: 19.05cm, margin: (x: 1.6cm, top: 1.4cm, bottom: 1.2cm))
#set text(font: ("Libertinus Sans", "New Computer Modern Sans", "Libertinus Serif"), size: 19pt)
#set par(leading: 0.55em)
#set list(spacing: 0.7em)
#show math.equation: set text(size: 19pt)
#show table: set text(size: 15pt)
#set table(stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none }, inset: (x: 8pt, y: 5pt))

#let accent = rgb("#1f5f99")
#let counter-slide = counter("slide")
#let slide(title, body) = {
  counter-slide.step()
  block(width: 100%, below: 0.6em)[
    #text(size: 28pt, weight: "bold", fill: accent)[#title]
    #v(-0.4em)
    #line(length: 100%, stroke: 1pt + accent)
  ]
  body
  place(bottom + right, dy: 0.6cm, text(size: 12pt, fill: gray)[#context counter-slide.display() #h(0.5em) L-BFGS for neural network training])
  pagebreak(weak: true)
}
#let img(path, width: 100%, height: auto) = image("../figures/" + path, width: width, height: height)
#let note(body) = block(fill: rgb("#eef4fa"), inset: 10pt, radius: 4pt, width: 100%, body)

// 1
#counter-slide.step()
#align(center + horizon)[
  #text(size: 34pt, weight: "bold", fill: accent)[Numerical Investigation of L-BFGS\ for Neural Network Training]
  #v(0.4em)
  #text(size: 22pt)[Convergence, Stability, and Computational Efficiency]
  #v(1.2em)
  Yasser Aboussikine #h(1.5em) Hamza Ifleh \
  #text(size: 16pt)[EGR 4333 Numerical Methods for Engineers · Al Akhawayn University · December 2026]
]
#pagebreak()

#slide[Motivation and question][
  #grid(columns: (1fr, 1fr), gutter: 1cm,
  [
    - Engineers need temperature fields again and again. A *surrogate* (here a small neural network) answers instantly once trained.
    - Training = minimising the error over the network's parameters: an *optimisation problem*.
  ],
  [
    - The *optimiser* decides cost, accuracy and whether training works at all.
    - Test case with an *exact* answer: a cooling rod. *When does its centre reach 30 °C?*
  ],
  )
  #align(center, img("e00_heat_problem.png", width: auto, height: 6.6cm))
  #note[*Question:* can L-BFGS train the network more efficiently and reliably than gradient descent, and how do its numerical parameters affect convergence, stability and accuracy?]
]

#slide[Model and data][
  #grid(columns: (0.9fr, 1.1fr), gutter: 0.8cm,
  [
    *Physics* (1D, constant $D$, no heat source)
    $ (partial T)/(partial t) = D (partial^2 T)/(partial x^2), quad T(0,t) = T(L,t) = 20 "°C" $
    *Exact solution* (ground truth)
    $ T = 20 + 60 sin(pi x\/L) e^(-t\/tau), quad tau approx 253 "s" $
    Centre at 30 °C: $t^* = 453.86$ s.

    *Data:* 1 000 random training points, 101 × 61 test grid. Inputs scaled to $[-1, 1]$.

    *Training:* $min_theta cal(L)(theta) = 1/N sum_i (hat(T)_i - T_i)^2$ over 337 numbers $theta$.
  ],
  [
    #img("e00_network.png")
    #text(size: 15pt)[Each neuron: $h = tanh(w dot "inputs" + b)$. tanh is smooth, which L-BFGS needs.]
  ],
  )
]

#slide[Why training is hard][
  #align(center, img("e00_challenges.png", width: auto, height: 8.6cm))
  #set text(size: 15pt)
  #show math.equation: set text(size: 15pt)
  #grid(columns: (1fr, 1fr, 1fr), gutter: 0.8cm,
  [*Ill-conditioned:* curvature differs by $10^9$ or more between directions. GD must use $alpha < 2\/lambda_max$, so it crawls along flat directions (cost $prop kappa$).],
  [*Non-convex:* 145 of 337 directions curve downwards at the start. A Newton-type step can point uphill, so safeguards are needed.],
  [*Flat valleys:* $>10^(26)$ equivalent weight vectors. Compare temperatures, never weights; the final convergence is slow.],
  )
]

#slide[L-BFGS: curvature without the Hessian][
  #grid(columns: (1fr, 1fr), gutter: 1.2cm,
  [
    - Newton: $p = -(nabla^2 cal(L))^(-1) g$, too costly to form.
    - Store pairs $s_k = theta_(k+1) - theta_k$, $y_k = g_(k+1) - g_k$, which satisfy $y_k approx nabla^2 cal(L) s_k$.
    - BFGS update of the inverse Hessian:
      $ H_(k+1) = V_k^top H_k V_k + rho_k s_k s_k^top, quad rho_k = 1\/(y_k^top s_k) $
    - *Limited memory:* keep only the last $m$ pairs, start from $gamma_k I$, and apply $H g$ by the *two-loop recursion*.
    - Cost $4 m n$ flops, memory $2 m n$ (vs $n^2$).
  ],
  [
    #text(size: 14pt, raw(
"q ← g
for i = newest … oldest:
    αi ← ρi siᵀq;   q ← q − αi yi
r ← γ q        γ = sᵀy / yᵀy (newest)
for i = oldest … newest:
    β ← ρi yiᵀr;    r ← r + (αi − β) si
p ← −r                       # = −H g
η ← strong Wolfe line search
store (s, y) only if sᵀy > 0", lang: none))
    #v(0.4em)
    #note[All of this is our own code. PyTorch only gives the network and its gradient.]
  ],
  )
]

#slide[Why the safeguards matter (with proofs)][
  - *Strong Wolfe:* $cal(L)(theta + eta p) <= cal(L)(theta) + c_1 eta g^top p$ and $abs(nabla cal(L)(theta + eta p)^top p) <= c_2 abs(g^top p)$, with $c_1 = 10^(-4)$, $c_2 = 0.9$.
  - *Prop. 1:* Wolfe $=>$ $y^top s >= eta (c_2 - 1) g^top p > 0$.
  - *Prop. 2:* $H_k$ SPD and $s^top y > 0$ $=>$ $H_(k+1)$ SPD, since $z^top H_(k+1) z = (V z)^top H (V z) + rho (s^top z)^2 > 0$.
  - So $p = -H g$ is always a descent direction.
  - *Zoutendijk:* $sum cos^2 theta_k norm(g_k)^2 < infinity$, so $norm(g_k) -> 0$ if $cos theta_k >= delta > 0$.
  - R-linear rate only for *uniformly convex* $cal(L)$ (Liu & Nocedal 1989). Our loss is non-convex, so we expect only a *stationary point*.
]

#slide[Verification][
  #grid(columns: (1fr, 1fr), gutter: 1.2cm,
  [
    - Two-loop vs explicit BFGS matrix: agree to $10^(-10)$
    - Autograd vs finite differences: $10^(-5)$; Hessian-vector products: $4 times 10^(-11)$
    - Every step satisfies the Wolfe conditions; Rosenbrock solved
    - *Quadratic* $1/2 z^top A z - b^top z$ with known $z^*$:
      - GD cost $prop kappa$, as theory says
      - L-BFGS cost $prop sqrt(kappa)$
    - Same effort as SciPy and PyTorch L-BFGS on the network (333 / 329 / 327 evaluations to loss $10^(-5)$)
  ],
  img("e01_quadratic.png"),
  )
]

#slide[Numerical parameters][
  #img("e04_memory.png")
  #grid(columns: (1fr, 1fr), gutter: 1cm,
  [
    *Memory $m$:* cost to loss $10^(-5)$ falls 1 295 → 230; accuracy saturates at $m = 10$.
  ],
  [
    *Initial step $eta_0$:* 1 is best (333 evals). 4 needs backtracking; 0.25 takes short steps (+60 % iterations).
  ],
  )
  #note[*GD step:* stable only if $alpha < 2\/lambda_max = 0.37$; it diverges from 0.5. Best $alpha = 0.1$. GD settles at $lambda_max = 2\/alpha$ ("edge of stability").]
]

#slide[Convergence and stopping][
  #img("e06_convergence.png")
  - Test error falls about 3× per decade of $epsilon$ down to $10^(-6)$, then the tail is very slow: we use $epsilon = 10^(-6)$.
  - Slow tail explained: Hessian at the solution has 117 small negative eigenvalues and near-zero ones (flat valley), so convex theory does not apply.
  - Zoutendijk check: $cos theta_k > 0$ at every iteration, and all curvature pairs stored.
]

#slide[L-BFGS vs gradient descent][
  #align(center, img("e09_comparison.png", width: 72%))
  #grid(columns: (1.15fr, 1fr), gutter: 1cm,
  table(
    columns: 4,
    table.header[][evals to 0.1 °C][RMSE at 20k][time to 0.1 °C],
    [GD ($alpha = 0.1$)], [never], [0.62 °C], [—],
    [GD + Armijo], [never], [0.74 °C], [—],
    [Adam], [13 429], [0.071 °C], [7.7 s],
    [*L-BFGS (ours)*], [*610*], [*0.012 °C*], [*0.49 s*],
  ),
  [
    - GD with the same line search does not help: *curvature* is what wins.
    - 1.6× costlier per evaluation, 20× fewer evaluations than Adam.
    - SciPy and PyTorch L-BFGS trace the same curves.
  ],
  )
]

#slide[Stability vs model sensitivity][
  #img("e07_stability.png")
  - 20 seeds: 0.012 °C (IQR 0.010–0.014) vs GD 0.62 °C. No poor minima.
  - *Noise:* our L-BFGS and SciPy's grow the same way, below $sigma sqrt(p\/N)$, so this is *model sensitivity, not instability*.
  - $10^(-12)$ change in $theta_0$: weights change 11 %, temperatures only 0.03 °C. float32 stalls at 0.024 °C.
]

#slide[Where it breaks][
  #img("e08_failures.png")
  - No line search, $eta = 4$: *diverges*. Unscaled inputs: 5.2 °C instead of 0.012.
  - Safeguard and restart off (non-convex test): $s^top y < 0$ → uphill direction → line search fails far from the minimum.
  - Mini-batch gradients: noisy $y_k$, so L-BFGS fails after 8 epochs, while SGD keeps going.
]

#slide[Answer and conclusions][
  #grid(columns: (1fr, 1fr), gutter: 1cm,
  [
    *Centre reaches 30 °C at:*
    - exact: *453.86 s*
    - L-BFGS: *453.64 s* (453.3–453.9 over seeds)
    - GD: 464.18 s (449–473)

    Learned physics: decay rate matches $D pi^2\/L^2$ to 0.004 %, PDE residual 3 % of $partial T\/partial t$.
    Limitation: no extrapolation past 600 s.
  ],
  [
    - L-BFGS wins when gradients are *exact*, the loss is *smooth*, $n$ is moderate and accuracy matters.
    - Use $m = 10$, $eta_0 = 1$, $epsilon = 10^(-6)$, float64, scaled inputs.
    - The line search and the curvature safeguard are essential, as the failure cases show.
    - Not for stochastic / large-data training.
    #v(0.5em)
    #align(center, text(size: 24pt, weight: "bold", fill: accent)[Thank you. Questions?])
  ],
  )
]
