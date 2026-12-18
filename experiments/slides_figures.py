"""Figures for the presentation. Teaching illustrations plus simplified views of saved results.

One small example runs through the slides: a neuron ŷ = w₁x₁ + w₂x₂ with samples (1,1) → 3 and
(1,2) → 5, started at w = (1, 1). Its loss is an exact quadratic with minimum at w = (1, 2).

Run:  uv run python experiments/slides_figures.py     (about 20 s, reads results/*.csv)
"""

# How this file is organised: one function per figure. Each one draws a picture and saves it as
# figures/slides_<name>.png. Nothing here is used for the training or for the results: the result
# figures only read the CSV files written by the experiments E03 to E10.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Circle, FancyBboxPatch

from common import FIGURES, RESULTS, heat_problem
from lbfgs_heat import setup_torch
from lbfgs_heat.heat import Rod, exact_cooling_time, exact_temperature
from lbfgs_heat.lbfgs import LBFGSConfig, lbfgs

# One fixed colour per idea on all the slides: blue = L-BFGS, orange = gradient descent,
# purple = BFGS, green = Newton or "accepted", red = danger or failure.
BLUE, ORANGE, GREEN, PURPLE, RED, GRAY = "#1f5f99", "#e07b00", "#2a8c4a", "#7b3fa0", "#c0392b", "#8a949c"
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.spines.top": False, "axes.spines.right": False})

# The worked example
# One row per sample (x₁, x₂), then the two target values.
INPUTS = np.array([[1.0, 1.0], [1.0, 2.0]])
TARGETS = np.array([3.0, 5.0])
# A = [[2, 3], [3, 5]], with eigenvalues 0.146 and 6.854, so κ = 47: a narrow valley.
# The loss is the mean of 2 squares, so the factor 2 of the derivative and the 1/2 of the mean cancel.
A = INPUTS.T @ INPUTS  # Hessian of the mean squared error for N = 2
START, BEST = np.array([1.0, 1.0]), np.array([1.0, 2.0])


def loss(w):
    """Mean squared error of the neuron for the weights w = (w₁, w₂)."""
    return np.mean((INPUTS @ w - TARGETS) ** 2)


def grad(w):
    """Gradient of that loss. At the start (1, 1) it equals (-3, -5)."""
    return INPUTS.T @ (INPUTS @ w - TARGETS)


def gd_path(step, hessian=A, n=5000, tol=1e-3):
    """All the points visited by gradient descent, until the gradient is small or the run diverges."""
    path = [START]
    # For a quadratic the gradient is simply A·(w - minimum). 1e4 is the "it diverged" limit.
    while len(path) <= n and tol < np.linalg.norm(hessian @ (path[-1] - BEST)) < 1e4:
        path.append(path[-1] - step * hessian @ (path[-1] - BEST))
    return np.array(path)


def bfgs_path():
    """BFGS with the exact step length of a quadratic. Returns the weights and every H."""
    # BFGS starts with H = I: it knows nothing about the curvature yet.
    w, H = START, np.eye(2)
    path, matrices = [w], [H]
    # In 2D, with exact steps, two updates are enough to find the exact inverse Hessian.
    for _ in range(2):
        g = grad(w)
        p = -H @ g
        # For a quadratic the best step along p has a formula: η = -gᵀp / (pᵀAp). Then s = η·p.
        s = -(g @ p) / (p @ A @ p) * p
        # Change of the gradient along the move: this is all that BFGS sees of the curvature.
        y = grad(w + s) - g
        rho = 1 / (y @ s)
        # The BFGS update, written exactly as on the slide: H = V·H·Vᵀ + ρ·s·sᵀ.
        V = np.eye(2) - rho * np.outer(s, y)
        H = V @ H @ V.T + rho * np.outer(s, s)
        w = w + s
        path.append(w)
        matrices.append(H)
    return np.array(path), matrices


def contours(ax, xlim=(0.0, 2.2), ylim=(0.9, 2.5), hessian=A):
    """Background shared by all the 2D pictures: level lines of the loss, the start and the minimum."""
    g1, g2 = np.meshgrid(np.linspace(*xlim, 200), np.linspace(*ylim, 200))
    d1, d2 = g1 - BEST[0], g2 - BEST[1]
    values = 0.5 * (hessian[0, 0] * d1**2 + 2 * hessian[0, 1] * d1 * d2 + hessian[1, 1] * d2**2)
    # Levels spaced on a log scale, otherwise the bottom of the valley would be empty.
    levels = np.geomspace(0.01, 12, 10)
    ax.contourf(g1, g2, np.log(values + 1e-3), levels=np.log(levels), cmap="Blues", alpha=0.55, extend="both")
    ax.contour(g1, g2, values, levels=levels, colors="steelblue", linewidths=0.8)
    ax.plot(*BEST, "*", color="black", ms=16, zorder=6)
    ax.plot(*START, "o", color="black", ms=8, zorder=6)
    ax.set(xlim=xlim, ylim=ylim, xlabel="weight w₁", ylabel="weight w₂")


def save(fig, name):
    """Save the figure under a common name and free its memory."""
    fig.tight_layout()
    fig.savefig(FIGURES / f"slides_{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def rod():
    """Left: the rod at four times, as coloured bars. Right: centre temperature and the 30 °C question."""
    r = Rod()
    x = torch.linspace(0, r.length, 300)
    fig = plt.figure(figsize=(12, 4.2))
    grid = fig.add_gridspec(4, 2, width_ratios=[1.15, 1], hspace=0.35, wspace=0.28)
    for i, time in enumerate((0, 100, 300, 600)):
        ax = fig.add_subplot(grid[i, 0])
        temp = exact_temperature(x, torch.full_like(x, time), r).numpy()
        # A one-row image: the colour is the temperature, with the same 20-80 °C scale for all the bars.
        im = ax.imshow(temp[None, :], aspect="auto", cmap="inferno", vmin=20, vmax=80, extent=(0, 50, 0, 1))
        ax.set_yticks([])
        ax.set_ylabel(f"{time} s", rotation=0, ha="right", va="center")
        ax.set_xticks([0, 25, 50] if i == 3 else [])
        ax.text(25, 0.5, f"{temp.max():.0f} °C", ha="center", va="center", color="black" if temp.max() > 60 else "white", weight="bold")
    ax.set_xlabel("position along the rod (cm)")
    ax = fig.add_subplot(grid[:, 1])
    t = torch.linspace(0, r.t_end, 300)
    t_star = exact_cooling_time(30.0, r)
    ax.plot(t, exact_temperature(torch.full_like(t, r.length / 2), t, r), color=RED, lw=3)
    ax.axhline(30, color=GRAY, ls="--")
    ax.plot([t_star], [30], "o", color="black", ms=9)
    ax.annotate(f"30 °C at\nt* = {t_star:.1f} s", (t_star, 30), xytext=(330, 55), arrowprops={"arrowstyle": "->"}, weight="bold")
    ax.set(xlabel="time (s)", ylabel="temperature at the centre (°C)")
    fig.savefig(FIGURES / "slides_rod.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def neuron():
    """One neuron: inputs × weights, plus bias, then tanh."""
    fig, ax = plt.subplots(figsize=(11, 3.7))
    for y, name, weight in ((1.1, "x", "w₁"), (-1.1, "t", "w₂")):
        ax.add_patch(Circle((0, y), 0.42, facecolor="#f4c542", edgecolor="black"))
        ax.text(0, y, name, ha="center", va="center", fontsize=17)
        ax.annotate("", (3.0, 0.28 * np.sign(y)), (0.45, y), arrowprops={"arrowstyle": "->", "lw": 2, "color": BLUE})
        ax.text(1.6, 0.98 * np.sign(y), weight, color=BLUE, fontsize=17, ha="center", va="center", weight="bold")
    ax.annotate("", (3.5, -0.62), (3.5, -1.5), arrowprops={"arrowstyle": "->", "lw": 2, "color": GREEN})
    ax.text(3.5, -1.75, "bias b", color=GREEN, fontsize=15, ha="center", weight="bold")
    ax.add_patch(Circle((3.5, 0), 0.58, facecolor="#dbe9f6", edgecolor="black"))
    ax.text(3.5, 0, "Σ", ha="center", va="center", fontsize=22)
    ax.annotate("", (6.0, 0), (4.12, 0), arrowprops={"arrowstyle": "->", "lw": 2})
    ax.text(5.05, 0.25, "z", fontsize=17, ha="center")
    ax.add_patch(FancyBboxPatch((6.05, -0.95), 2.3, 1.9, boxstyle="round,pad=0.05", facecolor="#dbe9f6", edgecolor="black"))
    u = np.linspace(-1, 1, 100)
    ax.plot([6.15, 8.25], [0, 0], color=GRAY, lw=0.8)
    ax.plot([7.2, 7.2], [-0.85, 0.85], color=GRAY, lw=0.8)
    ax.plot(7.2 + u, 0.75 * np.tanh(3 * u), color=RED, lw=3)
    ax.text(7.2, 1.2, "tanh", ha="center", fontsize=15, weight="bold", color=RED)
    ax.annotate("", (10.2, 0), (8.45, 0), arrowprops={"arrowstyle": "->", "lw": 2})
    ax.text(10.3, 0, "h", fontsize=19, va="center")
    ax.set(xlim=(-0.6, 10.8), ylim=(-2.05, 1.7))
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "neuron")


def training():
    """Network before and after training, and the image of "walking downhill" on the loss."""
    p = heat_problem(0)
    # A short real training (1500 evaluations), enough for the two curves to coincide on the slide.
    trained = lbfgs(p.obj, p.theta0, LBFGSConfig(max_evals=1500)).x
    r = Rod()
    t = torch.linspace(0, r.t_end, 200)
    centre = torch.full_like(t, r.length / 2)
    inputs = p.scaler.inputs(centre, t)
    exact = exact_temperature(centre, t, r).numpy()
    fig = plt.figure(figsize=(12.5, 4.1))
    for i, (theta, title) in enumerate(((p.theta0, "before training: random weights"), (trained, "after training"))):
        ax = fig.add_subplot(1, 3, i + 1)
        predicted = p.scaler.temperature(p.obj.predict(theta, inputs)).numpy()
        # The red bars are the errors that the loss squares and averages.
        ax.vlines(t[::12], exact[::12], predicted[::12], color=RED, lw=1.5, alpha=0.7, label="errors")
        ax.plot(t, exact, color="black", lw=2.5, label="exact")
        ax.plot(t, predicted, color=BLUE, lw=2.5, ls="--", label="network")
        ax.set(title=title, xlabel="time (s)", ylabel="centre temperature (°C)" if i == 0 else "")
        ax.legend(fontsize=11, frameon=False)
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    g1, g2 = np.meshgrid(np.linspace(-2, 2, 60), np.linspace(-2, 2, 60))
    f = lambda a, b: 0.5 * a**2 + 0.9 * b**2
    ax.plot_surface(g1, g2, f(g1, g2), cmap="Blues_r", alpha=0.75, linewidth=0)
    # Drawn by hand to illustrate the idea. This path is not the result of a run.
    steps = np.array([[-1.8 * 0.6**k, -1.7 * 0.45**k] for k in range(6)])
    ax.plot(steps[:, 0], steps[:, 1], f(steps[:, 0], steps[:, 1]) + 0.12, "o-", color=RED, ms=6, lw=2.5, zorder=10)
    ax.set(title="training = walking downhill", xlabel="weight 1", ylabel="weight 2", xticks=[], yticks=[], zticks=[])
    ax.set_zlabel("loss", labelpad=-12)
    ax.view_init(32, -115)
    save(fig, "training")


def backprop():
    """A tiny network with numbers: forward pass in blue, chain rule backwards in orange."""
    x, y, w1, w2 = 1.0, 1.5, 0.5, 2.0
    # Forward: each value is computed from the previous one.
    z = w1 * x
    h = np.tanh(z)
    out = w2 * h
    # Backward: start from the loss and multiply by the local slope at each step (chain rule).
    d_out = 2 * (out - y)
    d_w2, d_h = d_out * h, d_out * w2
    # The derivative of tanh(z) is 1 - tanh(z)².
    d_z = d_h * (1 - h**2)
    d_w1 = d_z * x
    fig, ax = plt.subplots(figsize=(13, 4.3))
    nodes = [("x", x, 0), ("z = w₁x", z, 3), ("h = tanh z", h, 6), ("ŷ = w₂h", out, 9), ("L = (ŷ − y)²", (out - y) ** 2, 12)]
    for name, value, pos in nodes:
        ax.add_patch(FancyBboxPatch((pos - 0.85, -0.5), 1.7, 1.0, boxstyle="round,pad=0.05", facecolor="#eef4fa", edgecolor="black"))
        ax.text(pos, 0.18, name, ha="center", va="center", fontsize=13.5)
        ax.text(pos, -0.22, f"{value:.3g}", ha="center", va="center", fontsize=14, color=BLUE, weight="bold")
    for a in (0, 3, 6, 9):
        ax.annotate("", (a + 2.08, 0.22), (a + 0.92, 0.22), arrowprops={"arrowstyle": "->", "lw": 2.4, "color": BLUE})
    for a, value, name in ((9, d_out, "∂L/∂ŷ"), (6, d_h, "∂L/∂h"), (3, d_z, "∂L/∂z")):
        ax.annotate("", (a + 0.92, -0.25), (a + 2.08, -0.25), arrowprops={"arrowstyle": "->", "lw": 2.4, "color": ORANGE})
        ax.text(a, -0.95, f"{name} = {value:.2f}".replace("-", "−"), ha="center", color=ORANGE, fontsize=13.5, weight="bold")
    for pos, name, value, slope in ((3, "w₁", w1, d_w1), (9, "w₂", w2, d_w2)):
        ax.add_patch(Circle((pos, 1.75), 0.4, facecolor="#f4c542", edgecolor="black"))
        ax.text(pos, 1.75, name, ha="center", va="center", fontsize=15)
        ax.annotate("", (pos, 0.6), (pos, 1.33), arrowprops={"arrowstyle": "->", "lw": 2, "color": BLUE})
        ax.text(pos + 0.55, 1.95, f"value {value}", color=BLUE, fontsize=13, va="center")
        ax.text(pos + 0.55, 1.5, f"∂L/∂{name} = {slope:.2f}".replace("-", "−"), color=ORANGE, fontsize=14, va="center", weight="bold")
    ax.text(0, 2.35, "forward: compute values  →", color=BLUE, fontsize=14, weight="bold", ha="left")
    ax.text(12.9, -1.5, "←  backward: multiply slopes", color=ORANGE, fontsize=14, weight="bold", ha="right")
    ax.text(12, 0.85, f"target y = {y}", ha="center", fontsize=12.5)
    ax.set(xlim=(-1, 13), ylim=(-1.7, 2.6))
    ax.axis("off")
    save(fig, "backprop")
    print(f"backprop: ŷ={out:.3f} dŷ={d_out:.3f} dw2={d_w2:.3f} dh={d_h:.3f} dz={d_z:.3f} dw1={d_w1:.3f}")


def gd_first_step():
    """The first steps of gradient descent on the example, with α = 0.1: (1, 1) -> (1.3, 1.5)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    contours(ax)
    path = gd_path(0.1)
    ax.plot(path[:30, 0], path[:30, 1], "o-", color=ORANGE, ms=4, lw=1.5)
    ax.annotate("", path[1], path[0], arrowprops={"arrowstyle": "-|>", "lw": 3, "color": ORANGE, "shrinkA": 4, "shrinkB": 0})
    ax.text(0.93, 1.0, "start (1, 1)", ha="right", va="center")
    ax.text(0.55, 2.1, "minimum (1, 2)")
    ax.text(1.36, 1.4, "(1.3, 1.5)", color=ORANGE, weight="bold")
    save(fig, "gd_step")


def gd_fails():
    """Same method, start and minimum. Only the shape of the valley, then the step size, changes."""
    _, axes_dirs = np.linalg.eigh(A)
    # Same axes as A but eigenvalues 2.5 and 5: the valley is almost round (κ = 2).
    round_valley = axes_dirs @ np.diag([2.5, 5.0]) @ axes_dirs.T
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    # 2 / trace = 2 / (λ1 + λ2) is the best fixed step. The last case uses α = 0.3, just above the
    # stability limit 2 / 6.854 = 0.292, so it diverges.
    cases = ((round_valley, 2 / np.trace(round_valley), "round valley, κ = 2", ORANGE),
             (A, 2 / np.trace(A), "narrow valley, κ = 47", ORANGE),
             (A, 0.3, "narrow valley, α = 0.3", RED))
    for ax, (hessian, step, title, colour) in zip(axes, cases):
        contours(ax, (-0.2, 2.4), (0.8, 2.7), hessian)
        path = gd_path(step, hessian)
        shown = path[:40] if colour == RED else path
        ax.plot(shown[:, 0], shown[:, 1], "o-", color=colour, ms=3.5, lw=1.4)
        steps = len(path) - 1
        ax.set_title(f"{title}\n{'diverges' if colour == RED else f'{steps} steps'}", weight="bold", color=colour if colour == RED else "black")
        print(f"gd {title}: α={step:.3f}, {steps} steps")
    save(fig, "gd_fails")


def curvature():
    """What the eigenvalues of the Hessian mean: a bowl, a narrow valley and a saddle."""
    fig = plt.figure(figsize=(16.5, 4.2))
    ax = fig.add_subplot(1, 4, 1)
    u = np.linspace(-2, 2, 200)
    for c, colour, name in ((0.3, GREEN, "low: big steps are safe"), (1.2, ORANGE, "medium"), (5, RED, "high: only small steps")):
        ax.plot(u, 0.5 * c * u**2, color=colour, lw=3.2, label=name)
    ax.plot(0, 0, "*", color="black", ms=14, zorder=5)
    ax.set(ylim=(-0.1, 4.2), xticks=[], yticks=[], xlabel="one weight", ylabel="loss")
    ax.set_title("curvature in 1D", fontsize=13.5, weight="bold")
    ax.legend(fontsize=11, loc="upper center", framealpha=0.95)
    g1, g2 = np.meshgrid(np.linspace(-1, 1, 50), np.linspace(-1, 1, 50))
    shapes = ((1, 1, "bowl\nλ₁ = 1, λ₂ = 1"), (0.05, 1, "narrow valley\nλ₁ = 0.05, λ₂ = 1"), (-1, 1, "saddle\nλ₁ = −1, λ₂ = 1"))
    for i, (l1, l2, title) in enumerate(shapes):
        ax = fig.add_subplot(1, 4, i + 2, projection="3d")
        ax.plot_surface(g1, g2, 0.5 * (l1 * g1**2 + l2 * g2**2), cmap="Blues_r", alpha=0.8, linewidth=0)
        u = np.linspace(-1, 1, 50)
        ax.plot(u, 0 * u, 0.5 * l1 * u**2 + 0.015, color=ORANGE, lw=4, zorder=10, label="direction 1")
        ax.plot(0 * u, u, 0.5 * l2 * u**2 + 0.015, color=RED, lw=4, zorder=10, label="direction 2")
        ax.set(xticks=[], yticks=[], zticks=[], zlim=(-0.5, 1))
        ax.set_title(title, fontsize=13.5, weight="bold", y=0.98)
        ax.view_init(28, -60)
        if i == 2:
            ax.legend(loc="lower right", fontsize=11, frameon=False)
    save(fig, "curvature")


def newton_1d():
    """Newton in 1D: replace the curve by a parabola, jump to its bottom, and start again."""
    # The loss used here is e^θ - 2θ, with its first and second derivatives.
    f, df, ddf = lambda q: np.exp(q) - 2 * q, lambda q: np.exp(q) - 2, lambda q: np.exp(q)
    fig, ax = plt.subplots(figsize=(6.6, 4.7))
    q = np.linspace(-1.2, 2.0, 300)
    ax.plot(q, f(q), color="black", lw=3, label="true loss")
    point = 0.0
    for colour, name in ((ORANGE, "1st parabola"), (GREEN, "2nd parabola")):
        u = np.linspace(point - 1.1, point + 1.9, 200) if point == 0 else np.linspace(0.0, 1.6, 200)
        d = u - point
        ax.plot(u, f(point) + df(point) * d + 0.5 * ddf(point) * d**2, "--", color=colour, lw=2.2, label=name)
        # The bottom of the parabola: θ_new = θ - f'(θ) / f''(θ).
        new = point - df(point) / ddf(point)
        bottom = f(point) + df(point) * (new - point) + 0.5 * ddf(point) * (new - point) ** 2
        ax.plot(point, f(point), "o", color=colour, ms=10, zorder=5)
        ax.plot(new, bottom, "v", color=colour, ms=11, zorder=5)
        point = new
    ax.annotate("start", (0, 1), xytext=(-0.55, 0.72), arrowprops={"arrowstyle": "->"})
    ax.annotate("jump to the bottom\nof the parabola", (1, 0.5), xytext=(1.0, 0.12), ha="left", arrowprops={"arrowstyle": "->"}, color=ORANGE)
    ax.set(ylim=(0, 2.6), xlabel="weight θ", ylabel="loss")
    ax.legend(frameon=False, loc="upper center")
    save(fig, "newton_1d")


def newton_vs_gd():
    """On a quadratic Newton arrives in one step, whatever the shape of the valley."""
    fig, ax = plt.subplots(figsize=(6, 5))
    contours(ax, ylim=(0.6, 2.6))
    path = gd_path(2 / np.trace(A))
    ax.plot(path[:, 0], path[:, 1], "o-", color=ORANGE, ms=3.5, lw=1.1, label=f"gradient descent: {len(path) - 1} steps")
    ax.annotate("", BEST, START, arrowprops={"arrowstyle": "-|>", "lw": 4, "color": GREEN, "shrinkB": 6}, zorder=7)
    ax.plot([], [], color=GREEN, lw=4, label="Newton: 1 step")
    ax.legend(loc="lower right", fontsize=12)
    save(fig, "newton_2d")


def newton_saddle():
    """Newton looks for a point of zero slope, so it can stop at a saddle. L-BFGS only goes downhill."""
    # f = (a² - 1)² + b²: minima at (±1, 0) and a saddle at (0, 0).
    f = lambda a, b: (a**2 - 1) ** 2 + b**2
    g = lambda w: np.array([4 * w[0] * (w[0] ** 2 - 1), 2 * w[1]])
    hess = lambda w: np.diag([12 * w[0] ** 2 - 4, 2.0])
    start = np.array([0.25, 1.3])
    newton = [start]
    for _ in range(6):
        # Pure Newton step: solve H·p = -g, without any safeguard.
        newton.append(newton[-1] - np.linalg.solve(hess(newton[-1]), g(newton[-1])))
    newton = np.array(newton)

    def objective(w):
        w = w.numpy()
        return float(f(*w)), torch.tensor(g(w))

    track = []
    # The callback stores every visited point. `or {}` returns the empty dictionary that lbfgs expects.
    lbfgs(objective, torch.tensor(start), LBFGSConfig(), callback=lambda k, w: track.append(w.numpy().copy()) or {})
    track = np.array(track)
    fig, ax = plt.subplots(figsize=(6.4, 4.9))
    g1, g2 = np.meshgrid(np.linspace(-1.6, 1.6, 200), np.linspace(-1.0, 1.6, 200))
    ax.contourf(g1, g2, f(g1, g2), levels=np.geomspace(0.01, 6, 14), cmap="Blues", alpha=0.45, extend="both")
    ax.plot(newton[:, 0], newton[:, 1], "o-", color=GREEN, lw=3, ms=7, label="Newton: stops at the saddle")
    ax.plot(track[:, 0], track[:, 1], "s-", color=BLUE, lw=2, ms=5, label="L-BFGS: reaches a minimum")
    ax.plot([-1, 1], [0, 0], "*", color="black", ms=16)
    ax.plot(0, 0, "X", color=RED, ms=13, zorder=6)
    ax.text(-0.08, -0.28, "saddle", color=RED, ha="center", weight="bold")
    ax.text(1, -0.3, "minimum", ha="center")
    ax.text(-1, -0.3, "minimum", ha="center")
    ax.set(xlim=(-1.6, 1.6), ylim=(-1.0, 1.6), xlabel="θ₁", ylabel="θ₂")
    ax.legend(fontsize=11.5, loc="lower center")
    save(fig, "newton_saddle")
    print(f"saddle: Newton ends at {newton[-1].round(6)}, L-BFGS at {track[-1].round(6)}")


def secant():
    """Meaning of s and y: the curvature is estimated from two slopes, without any second derivative."""
    slope = lambda q: np.exp(q) - 2
    a, b = -0.3, 1.0
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    q = np.linspace(-1.2, 1.5, 200)
    ax.plot(q, slope(q), color="black", lw=3, label="slope of the loss, g(θ)")
    ax.plot([a, b], [slope(a), slope(b)], "o-", color=PURPLE, lw=3, ms=10, zorder=5)
    ax.plot([a, b, b], [slope(a), slope(a), slope(b)], "--", color=GRAY, lw=2)
    ax.text((a + b) / 2, slope(a) - 0.28, "s = change in weights", ha="center", color=BLUE, weight="bold")
    ax.text(b + 0.06, -0.35, "y = change\nin slope", color=ORANGE, weight="bold", va="center")
    ax.text(-0.62, 0.45, "curvature ≈ y / s", color=PURPLE, weight="bold", fontsize=15, ha="center")
    ax.text(a - 0.07, slope(a) + 0.1, "old θ", ha="right")
    ax.text(b - 0.07, slope(b) + 0.06, "new θ", ha="right")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set(xlabel="weight θ", ylabel="slope g", xlim=(-1.2, 1.7), ylim=(-2, 1.7))
    ax.legend(frameon=False, loc="upper left")
    save(fig, "secant")


def bfgs_example():
    """The worked example of the slides: the path, and how H becomes the exact inverse in two updates."""
    path, matrices = bfgs_path()
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 4.1), gridspec_kw={"width_ratios": [1.75, 1, 1, 1, 1]})
    ax = axes[0]
    contours(ax)
    ax.plot(path[:, 0], path[:, 1], "o-", color=PURPLE, lw=3, ms=8, zorder=5)
    for k, offset in ((0, (-0.12, -0.02)), (1, (0.08, -0.04)), (2, (-0.12, 0.1))):
        ax.text(path[k, 0] + offset[0], path[k, 1] + offset[1], f"w{'₀₁₂'[k]}", color=PURPLE, weight="bold", fontsize=15, ha="right" if offset[0] < 0 else "left")
    names = ("H₀: knows nothing", "H₁: after pair 1", "H₂: after pair 2", "true inverse A⁻¹")
    for ax, matrix, name in zip(axes[1:], [*matrices, np.linalg.inv(A)], names):
        ax.imshow(matrix, cmap="PuOr_r", vmin=-5.5, vmax=5.5)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=16, weight="bold")
        ax.set(xticks=[], yticks=[])
        ax.set_title(name, fontsize=13, weight="bold")
    save(fig, "bfgs_example")
    print("bfgs path", path.round(4).tolist(), "H2 − A⁻¹ max", np.abs(matrices[2] - np.linalg.inv(A)).max())


def wolfe():
    """Which step lengths does the Wolfe test accept? Too short / accepted / too long."""
    f = lambda e: 1 - 1.4 * e + 0.62 * e**2
    df = lambda e: -1.4 + 1.24 * e
    c1, c2 = 1e-4, 0.9
    e = np.linspace(0, 2.6, 2000)
    # The two Wolfe conditions, tested on 2000 values of η at once.
    ok = (f(e) <= 1 + c1 * e * df(0)) & (np.abs(df(e)) <= c2 * abs(df(0)))
    fig, ax = plt.subplots(figsize=(6.6, 4.7))
    ax.axvspan(e[ok].min(), e[ok].max(), color=GREEN, alpha=0.18)
    ax.axvspan(0, e[ok].min(), color=ORANGE, alpha=0.22)
    ax.axvspan(e[ok].max(), 2.6, color=RED, alpha=0.14)
    ax.plot(e, f(e), color="black", lw=3)
    ax.plot(0, 1, "o", color="black", ms=9)
    ax.plot(1, f(1), "o", color=GREEN, ms=11, zorder=5)
    ax.annotate("try η = 1 first", (1, f(1)), xytext=(0.62, 0.72), arrowprops={"arrowstyle": "->"}, color=GREEN, weight="bold")
    ax.axhline(1, color=GRAY, ls="--", lw=1)
    ax.text(0.2, 1.42, "too\nshort", ha="center", color=ORANGE, weight="bold")
    ax.text((e[ok].min() + e[ok].max()) / 2, 1.46, "accepted", ha="center", color=GREEN, weight="bold")
    ax.text((e[ok].max() + 2.6) / 2, 1.42, "too\nlong", ha="center", color=RED, weight="bold")
    ax.set(xlabel="step length η", ylabel="loss along the direction p", xlim=(0, 2.6), ylim=(0.1, 1.6))
    save(fig, "wolfe")


def two_loop_example():
    """The two loops on two round-number pairs, drawn as arrows: q shrinks, then r is built up."""
    g = grad(START)
    # Two past moves chosen so that the numbers are easy to follow by hand.
    moves = [np.array([1.0, 0.0]), np.array([1.0, -1.0])]  # oldest first
    # For each move: s, y = A·s, and ρ = 1 / (sᵀy).
    pairs = [(s, A @ s, 1 / (s @ A @ s)) for s in moves]
    q, qs, coefficients = g, [g], []
    # First loop, newest pair first: remove from q what each pair explains.
    for s, y, rho in reversed(pairs):
        a = rho * (s @ q)
        q = q - a * y
        coefficients.append(a)
        qs.append(q)
    # Middle: r = γ·q, with γ taken from the newest pair.
    s, y, _ = pairs[-1]
    r = (s @ y) / (y @ y) * q
    rs = [r]
    # Second loop, oldest pair first: add back a correction along each move.
    for (s, y, rho), a in zip(pairs, reversed(coefficients)):
        r = r + (a - rho * (y @ r)) * s
        rs.append(r)
    print("two loops: q", [v.round(3).tolist() for v in qs], "r", [v.round(3).tolist() for v in rs],
          "loss after p = -r:", round(loss(START - r), 4))

    fig, axes = plt.subplots(2, 1, figsize=(5, 7.6))
    panels = ((axes[0], qs, ORANGE, "loop 1: q shrinks", ["q = g", "after pair 2", "after pair 1"],
               [(-2.7, -5.2), (-0.8, -1.3), (0.3, 0.6)], (-3.8, 3.2), (-5.8, 1.3)),
              (axes[1], rs, GREEN, "loop 2: r becomes the step", ["r = γq", "after pair 1", "after pair 2\nr = H g"],
               [(0.08, 0.2), (-1.35, 0.27), (-0.55, -1.2)], (-1.4, 1.5), (-1.65, 0.5)))
    for ax, vectors, colour, title, names, places, xlim, ylim in panels:
        ax.axhline(0, color="lightgray", lw=1, zorder=0)
        ax.axvline(0, color="lightgray", lw=1, zorder=0)
        for vector, name, place, alpha in zip(vectors, names, places, (0.45, 0.7, 1.0)):
            ax.annotate("", vector, (0, 0), arrowprops=dict(arrowstyle="-|>", color=colour, lw=3.5, alpha=alpha, mutation_scale=20, shrinkA=0, shrinkB=0))
            ax.text(*place, name, color=colour, weight="bold", fontsize=14, va="center")
        ax.set(xlim=xlim, ylim=ylim)
        ax.set_title(title, weight="bold", fontsize=16)
    save(fig, "two_loop_example")


def memory_cost():
    """Memory against the number of weights: n² for BFGS, 2·m·n for L-BFGS (8 bytes per number)."""
    n = np.geomspace(1e2, 1e8, 100)
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.loglog(n, 8 * n**2, color=PURPLE, lw=3.5, label="BFGS: n² numbers")
    ax.loglog(n, 8 * 20 * n, color=BLUE, lw=3.5, label="L-BFGS, m = 10: 2mn numbers")
    ax.axhline(16e9, color=RED, ls="--", lw=1.5)
    ax.text(1.2e2, 2.6e10, "16 GB laptop", color=RED, fontsize=12)
    for size, colour in ((8 * 337**2, PURPLE), (8 * 20 * 337, BLUE)):
        ax.plot(337, size, "o", color=colour, ms=10, zorder=5)
    ax.annotate("our network\n(n = 337)", (337, 8 * 337**2), xytext=(1.5e2, 4e7), ha="left", arrowprops={"arrowstyle": "->"}, fontsize=12)
    ax.set_yticks([1e3, 1e6, 1e9, 1e12, 1e15], ["1 KB", "1 MB", "1 GB", "1 TB", "1000 TB"])
    ax.set(xlabel="number of weights n", ylabel="memory", ylim=(1e3, 3e17))
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)
    save(fig, "memory_cost")


def memory_study():
    """Results of E04: cost and final error for each memory m. m = 10, our choice, is highlighted."""
    table = pd.read_csv(RESULTS / "e04_memory_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    for ax, column, title, fmt in ((axes[0], "evals_to_rmse_0.1C_median", "gradient evaluations to 0.1 °C", "{:,.0f}"),
                                   (axes[1], "rmse_c_median", "final error (°C)", "{:.3f}")):
        bars = ax.bar(table["memory"].astype(str), table[column], color=[BLUE if m == 10 else "#b9cfe3" for m in table["memory"]])
        for bar, value in zip(bars, table[column]):
            ax.text(bar.get_x() + bar.get_width() / 2, value, fmt.format(value).replace(",", " "), ha="center", va="bottom", fontsize=12)
        ax.set_title(title, weight="bold", pad=14)
        ax.set(xlabel="memory m (pairs kept)", yticks=[])
        ax.spines["left"].set_visible(False)
    save(fig, "memory_study")


def comparison():
    """The main result. Left: error against cost (E03). Right: cost to reach 0.1 °C (E09, 10 seeds)."""
    gd = pd.read_csv(RESULTS / "e03_history_GD.csv").dropna(subset=["test_rmse_c"])
    lb = pd.read_csv(RESULTS / "e03_history_L-BFGS.csv").dropna(subset=["test_rmse_c"])
    summary = pd.read_csv(RESULTS / "e09_summary.csv").set_index("method")["evals_to_rmse_0.1C_median"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for data, colour, name in ((gd, ORANGE, "gradient descent"), (lb, BLUE, "L-BFGS (ours)")):
        ax.loglog(data["n_evals"], data["test_rmse_c"].cummin(), color=colour, lw=3.2, label=name)
    ax.axhline(0.1, color=GRAY, ls="--")
    ax.text(1.2, 0.072, "target: 0.1 °C", color=GRAY)
    ax.set(xlabel="gradient evaluations (cost)", ylabel="test error (°C)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.25)
    ax = axes[1]
    # GD never reached 0.1 °C, so its bar shows the whole budget and is labelled "not reached".
    values = [20_000, summary["Adam"], summary["L-BFGS (ours)"]]
    ax.barh(["gradient\ndescent", "Adam", "L-BFGS\n(ours)"], values, color=["#f3cfa3", "#c9ced2", BLUE])
    ax.text(10_000, 0, "not reached in 20 000", ha="center", va="center", weight="bold", color=ORANGE)
    ax.text(values[1] / 2, 1, f"{int(values[1] + 0.5):,}".replace(",", " "), ha="center", va="center", weight="bold")
    ax.text(values[2] + 350, 2, f"{values[2]:,.0f}", va="center", weight="bold", color=BLUE, fontsize=17)
    ax.set_title("gradient evaluations to reach 0.1 °C", weight="bold")
    ax.set(xticks=[], xlim=(0, 20_500))
    ax.spines["bottom"].set_visible(False)
    ax.invert_yaxis()
    save(fig, "comparison")


def failures():
    """Final error of L-BFGS in the cases in which something is done wrong (E07 and E08)."""
    unscaled = pd.read_csv(RESULTS / "e08_unscaled_summary.csv").query("method == 'lbfgs'").set_index("scale_inputs")["rmse_c_median"]
    batch = pd.read_csv(RESULTS / "e08_minibatch_summary.csv").set_index("method")["rmse_c_median"]["minibatch L-BFGS"]
    # Keep the float32 row of the precision table.
    single = pd.read_csv(RESULTS / "e07_precision_summary.csv")
    single = single[single.iloc[:, 0].astype(str).str.contains("32")]["rmse_c_median"].iloc[0]
    names = ["normal settings", "single precision (float32)", "inputs not scaled", "random mini-batches", "no line search, step 4"]
    # 60 is only the length of the last bar: that run diverges and has no real error.
    values = [unscaled[True], single, unscaled[False], batch, 60]
    fig, ax = plt.subplots(figsize=(11.5, 3.9))
    ax.barh(names, np.array(values) - 0.004, color=[BLUE, "#e8b96f", ORANGE, ORANGE, RED], left=0.004)
    for i, value in enumerate(values):
        label = "diverges: no usable answer" if i == 4 else f"{value:.3f} °C" if value < 1 else f"{value:.1f} °C"
        ax.text(value * 1.12 if i < 4 else 1.0, i, label, va="center", ha="left" if i < 4 else "center", weight="bold", color="white" if i == 4 else "black")
    ax.set_xscale("log")
    ax.set(xlim=(0.004, 60), xlabel="final test error of L-BFGS (°C, log scale)")
    ax.invert_yaxis()
    save(fig, "failures")
    print("failures", dict(zip(names, values)))


def answer():
    """The engineering answer: predicted time to reach 30 °C, one dot per seed, against the exact value."""
    table = pd.read_csv(RESULTS / "e10_physics.csv")
    exact = exact_cooling_time(30.0, Rod())
    fig, ax = plt.subplots(figsize=(11.5, 2.9))
    ax.plot([exact, exact], [-0.5, 1.5], color="black", lw=2)
    ax.text(exact, 1.62, f"exact: {exact:.2f} s", ha="center", weight="bold")
    for row, method, colour in ((1, "L-BFGS", BLUE), (0, "GD", ORANGE)):
        times = table[table["method"] == method]["cooling_time_s"]
        ax.plot(times, np.full(len(times), row), "o", color=colour, ms=11, alpha=0.55)
        ax.text(477, row, f"median {times.median():.2f} s", color=colour, weight="bold", va="center")
    ax.set_yticks([0, 1], ["gradient\ndescent", "L-BFGS"])
    ax.set(xlabel="predicted time for the centre to reach 30 °C (s), one dot per random seed", xlim=(446, 490), ylim=(-0.5, 1.9))
    save(fig, "answer")


if __name__ == "__main__":
    # Only a few figures need training, so a few threads make them faster.
    setup_torch(threads=4)
    for figure in (rod, neuron, training, backprop, gd_first_step, gd_fails, curvature, newton_1d, newton_vs_gd, newton_saddle,
                   secant, bfgs_example, wolfe, two_loop_example, memory_cost, memory_study, comparison, failures, answer):
        figure()
    print("figures written to", FIGURES)
