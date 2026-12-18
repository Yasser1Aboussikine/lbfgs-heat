// Defence slides (25). Build with:  uv run python report/build.py
#set document(title: "L-BFGS for Neural Network Training", author: ("Yasser Aboussikine", "Hamza Ifleh"))
#set page(width: 33.867cm, height: 19.05cm, margin: (x: 1.6cm, top: 1.4cm, bottom: 1.2cm))
#set text(font: ("Libertinus Sans", "New Computer Modern Sans", "Libertinus Serif"), size: 19pt)
#set par(leading: 0.55em)
#set list(spacing: 0.7em)
#show math.equation: set text(size: 19pt)
#show table: it => {
  set text(size: 17pt)
  show math.equation: set text(size: 17pt)
  it
}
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
#let img(path, width: 100%, height: auto) = image("../figures/" + path, width: width, height: height, fit: "contain")
#let note(body) = block(fill: rgb("#eef4fa"), inset: 10pt, radius: 4pt, width: 100%, body)

// Colours used everywhere: one per method
#let c-gd = rgb("#e07b00")
#let c-newton = rgb("#2a8c4a")
#let c-bfgs = rgb("#7b3fa0")
#let c-lbfgs = accent
#let c-bad = rgb("#c0392b")
#let fig(name, width: 100%, height: auto) = align(center, img("slides_" + name + ".png", width: width, height: height))
#let eq(body, size: 24pt, fill: rgb("#eef4fa")) = block(fill: fill, inset: (x: 14pt, y: 12pt), radius: 4pt, width: 100%, align(center, {
  show math.equation: set text(size: size)
  body
}))
#let box-step(title, body, color: accent) = block(width: 100%, stroke: 1.5pt + color, radius: 5pt, inset: 10pt, {
  text(fill: color, weight: "bold", title)
  v(-0.3em)
  body
})
#let arrow = align(center + horizon, text(size: 26pt, fill: accent, sym.arrow.r))
#let col(color, body) = text(fill: color, body)

// 1
#counter-slide.step()
#align(center + horizon)[
  #text(size: 34pt, weight: "bold", fill: accent)[Numerical Investigation of L-BFGS\ for Neural Network Training]
  #v(0.4em)
  #text(size: 22pt)[From gradient descent to Newton, BFGS and L-BFGS]
  #v(1.2em)
  Yasser Aboussikine #h(1.5em) Hamza Ifleh \
  #text(size: 16pt)[EGR 4333 Numerical Methods for Engineers · Al Akhawayn University · December 2026]
]
#pagebreak()

// 2
#slide[The problem: a hot rod cools down][
  #fig("rod", height: 8cm)
  #grid(columns: (1fr, 1fr), gutter: 1cm,
    [*Heat equation* (physics of the rod)
     #eq(size: 20pt)[$ (partial T)/(partial t) = D (partial^2 T)/(partial x^2) $]],
    [*Exact solution* (both ends held at 20 °C)
     #eq(size: 20pt)[$ T(x,t) = 20 + 60 sin((pi x)/L) e^(-D pi^2 t \/ L^2) $]],
  )
  #note[*Engineering question:* when does the centre reach 30 °C?]
]

// 3
#slide[Motivation: why train a network for this?][
  #v(1.2em)
  #grid(columns: (1fr, 1.2cm, 1fr, 1.2cm, 1fr), align: horizon,
    box-step[Real part, no formula][3D shape, changing material, radiation. Needs a simulation: *minutes per run*.],
    arrow,
    box-step[Train a network once][Learn temperature from a few hundred simulations.],
    arrow,
    box-step[Ask thousands of questions][Each answer takes *microseconds*. This is a _surrogate model_.],
  )
  #v(1.5em)
  #grid(columns: (1fr, 1fr), gutter: 1cm,
    [
      *The hard step is training*
      - Training means finding the best weights.
      - The *optimiser* finds them. It decides the cost, the accuracy, and whether training works at all.
    ],
    [
      *Why use a rod that has a formula?*
      - We do not need a network for this rod.
      - The formula lets us *measure every error exactly*, so we can judge the optimiser.
    ],
  )
  #v(1.2em)
  #note[*Our question:* can L-BFGS train the network faster and more accurately than gradient descent, and why?]
]

// 4
#slide[The neural network: 337 weights][
  #grid(columns: (1.2fr, 1fr), gutter: 0.8cm, align: horizon,
    [
      #img("e00_network.png")
      All weights and biases are stacked into one vector, #box[$theta in RR^337$.]
    ],
    [
      *Inside one neuron*
      #fig("neuron", height: 4.6cm)
      #eq(size: 20pt)[$ z = w_1 x + w_2 t + b, quad h = tanh(z) $]
      - *Weights* $w$: how much each input matters
      - *Bias* $b$: shifts the curve
      - *tanh*: bends the line, to fit curves
    ],
  )
  #note[*Why tanh?* It is smooth, and BFGS and L-BFGS need smooth curvature. ReLU has a corner.]
]

// 5
#slide[Training: make the error as small as possible][
  #fig("training", height: 7.8cm)
  #grid(columns: (1.1fr, 1fr), gutter: 1cm, align: horizon,
    eq[$ cal(L)(theta) = 1/N sum_(i=1)^N (hat(T)_i - T_i)^2 $],
    [
      - $cal(L)$ is the *loss*: the average squared error.
      - Each choice of the 337 weights gives one height on a landscape.
      - *Training = finding the lowest point.*
    ],
  )
  #note[*Training data:* 1 000 random points $(x, t)$ with their exact temperature.]
]

// 6
#slide[Backpropagation: which way is downhill?][
  We need the slope of the loss for every weight: the *gradient* $g = nabla cal(L)(theta)$.
  #fig("backprop", height: 7.9cm)
  #grid(columns: (1.25fr, 1fr), gutter: 1cm, align: horizon,
    eq(size: 21pt)[$ (partial L)/(partial w_1) = (partial L)/(partial hat(y)) dot (partial hat(y))/(partial h) dot (partial h)/(partial z) dot (partial z)/(partial w_1) $],
    [
      - *Chain rule:* multiply the slopes, from the end back to the start.
      - One backward pass gives *all 337 slopes at once*.
    ],
  )
]

// 7
#slide[Gradient descent: step against the slope][
  #grid(columns: (1.15fr, 1fr), gutter: 0.9cm,
    [
      #eq[$ theta_(k+1) = theta_k - alpha thin g_k $]
      $alpha$ is the *step size*. We choose it, and it stays fixed.

      *Example we keep for the whole talk:* a neuron #box[$hat(y) = w_1 x_1 + w_2 x_2$] and two samples, #box[$(1,1) -> 3$] and #box[$(1,2) -> 5$.]

      #table(columns: (auto, 1fr), inset: (x: 8pt, y: 6pt), stroke: (x, y) => (bottom: 0.4pt + gray),
        [Start], [$w = (1, 1)$, predictions $2$ and $3$],
        [Errors], [$-1$ and $-2$, so the loss is $(1 + 4)\/2 = 2.5$],
        [Gradient], [$g = (-3, -5)$],
        [Step, $alpha = 0.1$], [$w = (1,1) - 0.1 (-3,-5) = (1.3, 1.5)$],
        [New loss], [*0.265*, almost 10 times smaller],
      )
    ],
    fig("gd_step", height: 11.6cm),
  )
  #note[The first step is great. After that, progress almost stops. Why?]
]

// 8
#slide[Where gradient descent fails: narrow valleys][
  #fig("gd_fails", height: 7.9cm)
  #grid(columns: (1fr, 1fr), gutter: 1cm,
    [
      One step size must suit every direction:
      - *steep* across the valley: needs *small* steps
      - *flat* along the valley: needs *big* steps
    ],
    [
      With curvature $lambda$, each step multiplies the error by $1 - alpha lambda$. So GD diverges if
      #eq(size: 21pt)[$ alpha > 2\/lambda_max = 0.292 $]
    ],
  )
  #note[*Idea:* if we knew the curvature, we could take the right step in each direction. That is Newton's method.]
]

// 9
#slide[Curvature: the Hessian and its eigenvalues][
  #fig("curvature", height: 7.5cm)
  #grid(columns: (1fr, 1.1fr), gutter: 1cm,
    [
      The *Hessian* $A = nabla^2 cal(L)$ holds all the second derivatives: the curvature in every direction.
      #eq(size: 21pt)[$ A v = lambda v $]
      Eigenvector $v$: a natural direction. \ Eigenvalue $lambda$: the curvature along it.
    ],
    [
      - $lambda$ large: steep walls. $lambda$ near 0: flat floor.
      - $lambda < 0$: curves downwards.
      - *Condition number* $kappa = lambda_max \/ lambda_min$: how narrow the valley is. GD needs about $kappa$ times more steps.
      - Example: $lambda = 0.146$ and $6.854$, so $kappa = 47$.
      - *Our network:* 145 of 337 eigenvalues are negative at the start.
    ],
  )
]

// 10
#slide[Newton's method: jump to the bottom of a parabola][
  #grid(columns: (1fr, 1fr), gutter: 0.9cm,
    [
      *The method:* replace the loss by a parabola (Taylor)
      #fig("newton_1d", height: 5.4cm)
      #eq(size: 18pt)[$ cal(L)(theta + p) approx cal(L)(theta) + underbrace(g^top p, "slope") + underbrace(1/2 p^top A p, "curvature") $]
      #eq(size: 18pt)[$ "lowest point:" quad g + A p = 0 quad => quad p = -A^(-1) g $]
    ],
    [
      *On our example:* start at $(1, 1)$, $g = (-3, -5)$
      #fig("newton_2d", height: 5.4cm)
      #eq(size: 18pt)[$ A = mat(2, 3; 3, 5), quad p = -underbrace(mat(5, -3; -3, 2), A^(-1)) vec(-3, -5) = vec(0, 1) $]
      *Loss 0 in one step:* this loss _is_ a parabola.
    ],
  )
  #v(-0.4em)
  #note[$A^(-1)$ divides each direction by its own curvature: *big steps where flat, small steps where steep.*]
]

// 11
#slide[The limits of Newton's method][
  #grid(columns: (1.1fr, 1fr), gutter: 0.9cm, align: horizon,
    [
      #box-step(color: c-bad)[1. The Hessian is expensive to compute][Second derivatives for every pair of weights: $337^2 = 113 thin 569$ entries, at *every* step.]
      #v(0.1em)
      #box-step(color: c-bad)[2. The linear system is expensive to solve][Solving $A p = -g$ costs about $n^3$ operations. Ten times more weights: 1 000 times more work.]
      #v(0.1em)
      #box-step(color: c-bad)[3. It can go uphill][Newton looks for zero slope. If some $lambda < 0$, it can stop at a *saddle* or a maximum.]
    ],
    fig("newton_saddle", height: 10.2cm),
  )
  #v(0.2em)
  #note[*Can we get the benefit of $A^(-1)$ without ever computing $A$?* Yes: quasi-Newton methods.]
]

// 12
#slide[Quasi-Newton idea: learn curvature from the steps][
  #grid(columns: (1.15fr, 1fr), gutter: 0.9cm, align: horizon,
    [
      After each step we already know two things:
      #eq(size: 20pt)[$ #col(c-lbfgs)[$s_k$] &= theta_(k+1) - theta_k quad &"how far we moved" \ #col(c-gd)[$y_k$] &= g_(k+1) - g_k quad &"how the slope changed" $]
      Curvature is *change in slope ÷ distance*. With many weights:
      #eq(size: 20pt)[$ y_k approx A thin s_k $]
      We want $H approx A^(-1)$, so we ask for the *secant equation*:
      #eq(size: 22pt)[$ H_(k+1) thin y_k = s_k $]
    ],
    fig("secant", height: 10.6cm),
  )
  #note[This is the *secant method* for root finding, extended to many variables. It needs *no second derivatives*.]
]

// 13
#slide[BFGS: how the matrix H is updated][
  #eq(size: 27pt)[$ H_(k+1) = underbrace(V_k H_k V_k^top, #text(size: 15pt, fill: c-bfgs)[keep the old knowledge,\ erase what it said about this direction]) + underbrace(rho_k s_k s_k^top, #text(size: 15pt, fill: c-newton)[insert the\ new measurement]) quad quad
  cases(rho_k = 1\/(y_k^top s_k), V_k = I - rho_k s_k y_k^top) $]
  #grid(columns: (1fr, 1fr), gutter: 1cm,
    [
      *Why does it work?* Multiply by $y_k$.
      #set math.equation(numbering: none)
      $ V_k^top y_k = y_k - rho_k y_k (s_k^top y_k) = 0 $
      $ H_(k+1) y_k = 0 + rho_k s_k (s_k^top y_k) = s_k $
      The secant equation holds *exactly*.
    ],
    [
      *The BFGS algorithm*
      #set enum(spacing: 0.5em)
      + Start: $theta_0$ and $H_0 = I$
      + Direction: $p = -H g$
      + Line search: choose the step length $eta$
      + Move: $theta <- theta + eta p$
      + Measure $s$ (move) and $y$ (change in slope)
      + Update $H$ with the formula above
      + Stop if $norm(g) < epsilon$, otherwise go to 2
    ],
  )
  #note[With $H_0 = I$, the first step is plain gradient descent. Each new pair turns $H$ into a better copy of $A^(-1)$.]
]

// 14
#slide[BFGS on our example: H learns the inverse Hessian][
  #fig("bfgs_example", height: 7.4cm)
  #table(columns: (auto, 1fr, 1fr), inset: (x: 8pt, y: 6pt),
    table.header[][*Iteration 1*][*Iteration 2*],
    [Direction $p = -H g$], [$(3, 5)$, same as gradient descent], [$(-0.064, 0.039)$, along the valley],
    [Best step length $eta$], [$0.146$], [$6.85$],
    [Pair $s$, $y$], [$(0.438, 0.730)$, $(3.06, 4.96)$], [$(-0.438, 0.270)$, $(-0.064, 0.039)$],
    [New weights], [$(1.438, 1.730)$, loss $0.019$], [$(1, 2)$, loss $0$],
  )
  #note[After 2 pairs in 2 dimensions, $H_2 = A^(-1)$ *exactly*, and we never computed $A$. GD needed 204 steps.]
]

// 15
#slide[Line search: how far to go, and why we never go uphill][
  #grid(columns: (1fr, 1.15fr), gutter: 0.9cm, align: horizon,
    fig("wolfe", height: 9.6cm),
    [
      BFGS gives a *direction* $p$. The line search picks the *length* $eta$, using the two *strong Wolfe conditions*:

      *1. The loss must drop enough* (not too long)
      #eq(size: 18pt)[$ cal(L)(theta + eta p) <= cal(L)(theta) + c_1 eta thin g^top p $]
      *2. The slope must flatten* (not too short)
      #eq(size: 18pt)[$ abs(nabla cal(L)(theta + eta p)^top p) <= c_2 abs(g^top p) $]
      We use $c_1 = 10^(-4)$ and $c_2 = 0.9$.
    ],
  )
  #v(0.2em)
  #grid(columns: (1fr, 1cm, 1fr, 1cm, 1fr, 1cm, 1fr), align: horizon,
    note(align(center)[Wolfe step]), arrow, note(align(center)[$s^top y > 0$]), arrow, note(align(center)[$H$ positive definite]), arrow, note(align(center)[$p = -H g$ is downhill]),
  )
]

// 16
#slide[The limits of BFGS: the matrix H][
  #grid(columns: (1fr, 1.1fr), gutter: 0.9cm, align: horizon,
    fig("memory_cost", height: 10.4cm),
    [
      #box-step(color: c-bad)[1. Memory][$H$ is a full $n times n$ matrix: $n^2$ numbers. \ One million weights: *8 TB*.]
      #v(0.1em)
      #box-step(color: c-bad)[2. Work per step][Computing $H g$ and updating $H$ both cost about $n^2$ operations.]
      #v(0.1em)
      #box-step(color: c-bad)[3. Old information stays][$H$ mixes *every* past pair. Pairs from far away describe a curvature that no longer applies.]
    ],
  )
  #note[With our 337 weights, BFGS would still fit (0.9 MB). *In general: can we use $H$ without storing it?*]
]

// 17
#slide[From BFGS to L-BFGS: unroll the formula][
  #let old(body) = text(fill: c-bfgs, body)
  BFGS overwrites $H$ after every step. Instead, let us *write out* its first two updates:
  #grid(columns: (1fr, 1fr), gutter: 0.8cm,
    box-step(color: c-bfgs)[Update with pair 1][#eq(size: 20pt)[$ old(H_1) = old(V_1 H_0 V_1^top + rho_1 s_1 s_1^top) $]],
    box-step[Update with pair 2][#eq(size: 20pt)[$ H_2 = V_2 thin old(H_1) thin V_2^top + rho_2 s_2 s_2^top $]],
  )
  #grid(columns: (4.6cm, 1fr), gutter: 0.5cm, align: horizon,
    [*Replace $old(H_1)$* by its formula],
    eq(size: 20pt)[$ H_2 = V_2 thin old((V_1 H_0 V_1^top + rho_1 s_1 s_1^top)) thin V_2^top + rho_2 s_2 s_2^top $],
    [*Multiply out* the bracket],
    eq(size: 22pt)[$ H_2 = underbrace(V_2 V_1 thin H_0 thin V_1^top V_2^top, #text(size: 15pt)[starting guess,\ corrected by both pairs]) + underbrace(rho_1 V_2 thin s_1 s_1^top V_2^top, #text(size: 15pt)[what pair 1 taught us,\ corrected by pair 2]) + underbrace(rho_2 s_2 s_2^top, #text(size: 15pt)[what pair 2\ taught us]) $],
  )
  #note[*$old(H_1)$ is gone.* $H_2$ now needs only $H_0$ and the pairs, because $rho$ and $V$ are computed from $s$ and $y$. So we can *store the pairs instead of the matrix*.]
]

// 18
#let pair(body, kept) = box(width: 3.9cm, height: 1.3cm, radius: 4pt, stroke: 1pt + (if kept { accent } else { gray }), fill: if kept { rgb("#d5e5f3") } else { rgb("#f2f2f2") },
  align(center + horizon, { show math.equation: set text(size: 15pt, fill: if kept { black } else { gray }); body }))
#slide[L-BFGS: the unrolled formula with two changes][
  #box-step[Change 1: keep only the last $m$ pairs][
    #align(center, stack(dir: ltr, spacing: 0.2cm,
      ..(([$s_1, y_1$], false), ([$s_2, y_2$], false), ([$dots$], false), ([$s_(k-m), y_(k-m)$], true), ([$dots$], true), ([$s_(k-2), y_(k-2)$], true), ([$s_(k-1), y_(k-1)$], true)).map(((t, kept)) => pair(t, kept))))
    #v(-0.4em)
    #grid(columns: (3fr, 4fr), align: center, text(fill: gray)[forgotten], text(fill: accent, weight: "bold")[memory: the $m$ newest pairs])
    #v(-0.2em)
    Otherwise the list would grow at every iteration.
  ]
  #box-step(color: c-newton)[Change 2: replace $H_0$ by $gamma I$][
    #grid(columns: (1fr, 1.5fr), gutter: 0.8cm, align: horizon,
      eq(size: 19pt)[$ gamma = (s^top y)/(y^top y) " (newest pair)" $],
      [One number that stands in for the forgotten pairs. It gives the step the right *scale*, and is refreshed every iteration.],
    )
  ]
  #grid(columns: (1.45fr, 1fr), gutter: 0.8cm, align: horizon,
    [
      With $m = 2$:
      #eq(size: 18pt)[$ H = V_2 V_1 (gamma I) V_1^top V_2^top + rho_1 V_2 s_1 s_1^top V_2^top + rho_2 s_2 s_2^top $]
    ],
    table(columns: (1fr, auto, auto),
      table.header[][*BFGS*][*L-BFGS*],
      [Stores], [$n^2$], [$2 m n$],
      [Our network], [113 569], [*6 740*],
      [1 million weights], [8 TB], [*160 MB*],
    ),
  )
]

// 19
#slide[Why L-BFGS never needs the matrix H][
  We only need the *vector* $H g$. And $H$ is made of pieces like $s s^top$. Take $s = (1, -1)$ and $g = (-3, -5)$:
  #grid(columns: (1fr, 1.6cm, 1fr), align: horizon,
    box-step(color: c-bad)[Build the matrix first][
      #eq(size: 20pt)[$ (s s^top) g = mat(1, -1; -1, 1) vec(-3, -5) = vec(2, -2) $]
      One million weights: $10^12$ numbers.
    ],
    align(center, text(size: 30pt, weight: "bold", fill: accent)[=]),
    box-step(color: c-newton)[Multiply the vectors first][
      #eq(size: 20pt)[$ s underbrace((s^top g), "one number") = vec(1, -1) dot 2 = vec(2, -2) $]
      One million weights: one dot product.
    ],
  )
  *The other piece, $V^top = I - rho thin y s^top$, works the same way:*
  #eq(size: 23pt)[$ V^top g = g - rho thin y thin (s^top g) = g - a thin y, quad quad a = rho thin s^top g $]
  #note[*This is one line of the algorithm on the next slide.* Each line applies one matrix to a vector, without building it. So $H$ is never stored or recalculated: only the pairs $(s, y)$ are kept.]
]

// 20
#let walk(active, color, dir) = {
  set text(size: 13pt)
  align(center, stack(dir: ltr, spacing: 0.15cm, ..range(1, 6).map(i => box(width: 1.35cm, height: 0.9cm, radius: 3pt,
    stroke: 1.2pt + (if i == active { color } else { gray }), fill: if i == active { color } else { white },
    align(center + horizon, text(fill: if i == active { white } else { gray.darken(30%) }, weight: "bold")[pair #i])))))
  align(center, text(size: 14pt, fill: color, weight: "bold", if dir == "left" [#sym.arrow.l.long #h(0.2em) walk backward] else [walk forward #h(0.2em) #sym.arrow.r.long]))
}
#slide[The two-loop recursion: H·g without H][
  #grid(columns: (1fr, 0.9cm, 0.55fr, 0.9cm, 1fr), align: horizon,
    box-step(color: c-gd)[Loop 1: newest → oldest][
      #walk(4, c-gd, "left")
      Start with $q = g$. For each pair:
      #eq(size: 19pt)[$ a_i &= rho_i thin s_i^top q \ q &<- q - a_i y_i $]
      #text(size: 16pt)[Removes what each pair explains.]
    ],
    arrow,
    box-step(color: c-bfgs)[Scale][
      #eq(size: 19pt)[$ r = gamma thin q $]
      #text(size: 16pt)[The first guess handles the rest.]
    ],
    arrow,
    box-step(color: c-newton)[Loop 2: oldest → newest][
      #walk(2, c-newton, "right")
      For each pair:
      #eq(size: 19pt)[$ b_i &= rho_i thin y_i^top r \ r &<- r + (a_i - b_i) s_i $]
      #text(size: 16pt)[Adds each measured step back.]
    ],
  )
  #v(-0.3em)
  #eq(size: 22pt)[$ r = H g quad => quad p = -r, quad quad "cost" approx 4 m n "operations instead of" n^2 $]
  #v(-0.3em)
  #note[The result is *the same* as building $H$ from those pairs. \ *Full step:* two loops → Wolfe line search → store the new pair if $s^top y > 0$ → drop the oldest pair.]
]

// 21
#slide[L-BFGS by hand, with two stored pairs][
  At $w = (1, 1)$ with $g = (-3, -5)$. Two pairs with round numbers, from the same loss ($y = A s$):
  #grid(columns: (1.95fr, 1fr), gutter: 0.6cm, align: horizon,
    [
      #table(columns: (auto, auto, 1fr, auto), inset: (x: 7pt, y: 9pt), stroke: (x, y) => (bottom: 0.4pt + gray),
        [], [*Pair*], [*Coefficient*], [*Vector*],
        [Memory], [1 (older)], [$rho_1 = 1\/2$], [$s_1 = (1, 0)$, #h(0.3em) $y_1 = (2, 3)$],
        [], [2 (newer)], [$rho_2 = 1$], [$s_2 = (1, -1)$, #h(0.3em) $y_2 = (-1, -2)$],
        col(c-gd)[*Loop 1*], [2], [$a_2 = rho_2 s_2^top q = 2$], [$q = g - 2 y_2 = (-1, -1)$],
        [], [1], [$a_1 = rho_1 s_1^top q = -0.5$], [$q = q + 0.5 y_1 = (0, 0.5)$],
        col(c-bfgs)[*Scale*], [2], [$gamma = 1\/5 = 0.2$], [$r = gamma q = (0, 0.1)$],
        col(c-newton)[*Loop 2*], [1], [$b_1 = rho_1 y_1^top r = 0.15$], [$r = r - 0.65 s_1 = (-0.65, 0.1)$],
        [], [2], [$b_2 = rho_2 y_2^top r = 0.45$], [$r = r + 1.55 s_2 = (0.9, -1.45)$],
        [*Step*], [], [$p = -r$], [$bold(p = (-0.9, 1.45))$],
      )
    ],
    fig("two_loop_example", height: 11cm),
  )
  #note[The loss drops from 2.5 to *0.101*. The matrix built from these pairs gives the same $r$, but we never built it.]
]

// 22
#slide[What we built and how we set it][
  #grid(columns: (1fr, 1.25fr), gutter: 0.9cm,
    [
      *Our own L-BFGS code.* PyTorch only supplies the network and its gradient.

      *Checks*
      - Two-loop = explicit BFGS matrix to $10^(-10)$
      - Gradients match finite differences to $10^(-5)$
      - Cost to reach a loss of $10^(-5)$, in gradient evaluations:
      #table(columns: (1fr, 1fr, 1fr), align: center,
        table.header[*Ours*][*SciPy*][*PyTorch*],
        [333], [329], [327])
    ],
    [
      *Choosing the memory $m$*
      #fig("memory_study", width: 100%)
    ],
  )
  #v(0.2em)
  #table(columns: (auto, auto, 1fr), inset: (x: 8pt, y: 6pt),
    table.header[*Setting*][*Value*][*Reason*],
    [Memory $m$], [10], [The final error stops improving after 10],
    [First step tried $eta_0$], [1], [Accepted almost every time (1.1 evaluations per iteration)],
    [Stop when $norm(g) <$], [$10^(-6)$], [Tighter costs far more and gains little: 0.012 → 0.007 °C],
    [GD step $alpha$], [0.1], [Best of 11 tested. Theory limit $2\/lambda_max = 0.37$, and it diverges from 0.5],
  )
]

// 23
#slide[Result: L-BFGS is far faster and more accurate][
  #fig("comparison", height: 9.3cm)
  #grid(columns: (1.2fr, 1fr), gutter: 1cm, align: horizon,
    table(columns: (1fr, auto, auto),
      table.header[*Method*][*Final error*][*Time to 0.1 °C*],
      [Gradient descent (best $alpha$)], [0.62 °C], [never],
      [Adam], [0.071 °C], [7.7 s],
      [*L-BFGS (ours)*], [*0.012 °C*], [*0.49 s*],
    ),
    [
      - About *50 times* more accurate than GD
      - *22 times* fewer evaluations than Adam
      - GD with a line search does not help: the gain comes from *curvature*
    ],
  )
  #text(size: 14pt, fill: gray.darken(30%))[Medians over 10 random seeds, at most 20 000 gradient evaluations. Adam reached 0.1 °C in 8 of 10 runs. Curves: seed 0.]
]

// 24
#slide[Is it reliable, and when does it fail?][
  #fig("failures", height: 7.1cm)
  #grid(columns: (1fr, 1fr), gutter: 1cm,
    [
      *What breaks it*
      - *No line search:* steps too long, so it diverges
      - *Unscaled inputs:* a much narrower valley
      - *Mini-batches:* $y$ measures noise, not curvature
    ],
    [
      *What it survives*
      - *20 random starts:* 0.012 °C typical, no bad run
      - *Noisy data:* the error stays below the noise level
      - *Tiny changes to the start:* same temperatures (within 0.07 °C)
    ],
  )
  #note[*No global guarantee:* the loss is not convex, so theory only promises a point where the slope is zero.]
]

// 25
#slide[Answer and conclusions][
  #fig("answer", height: 4.9cm)
  #grid(columns: (1fr, 1.95fr), gutter: 0.8cm,
    [
      *The centre reaches 30 °C at*
      - Exact: *453.86 s*
      - L-BFGS: *453.64 s*
      - Gradient descent: *464.18 s*

      *Limit:* only valid up to 600 s. Beyond that, the error grows to 4 °C.
    ],
    table(columns: (auto, 1fr, auto, 1.25fr), inset: (x: 7pt, y: 6.5pt),
      table.header[*Method*][*Curvature*][*Stores*][*Use it when*],
      col(c-gd)[GD], [none], [$n$], [noisy gradients, huge data],
      col(c-newton)[Newton], [exact], [$n^2$], [very few weights],
      col(c-bfgs)[BFGS], [learned, all steps], [$n^2$], [up to about 1 000 weights],
      col(c-lbfgs)[*L-BFGS*], [learned, last $m$ steps], [$2 m n$], [*exact gradients, large n*],
    ),
  )
  #note[*L-BFGS gets much of Newton's benefit at close to the cost of gradient descent*, if the loss is smooth.]
  #align(center, text(size: 20pt, weight: "bold", fill: accent)[Thank you. Questions?])
]
