"""Explanatory figures for the report's first section (no experiment results, only illustrations).

- e00_heat_problem.png: the exact temperature field, the training points and the 30 °C question
- e00_network.png: the 2 → 16 → 16 → 1 network and where its 337 parameters are
- e00_challenges.png: why training is hard (ill-conditioning and non-convexity), shown on a
  2D toy quadratic and on the real network's Hessian

Run:  uv run python experiments/e00_illustrations.py
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyBboxPatch

from common import FIGURES, heat_problem
from lbfgs_heat import setup_torch
from lbfgs_heat.curvature import dense_hessian
from lbfgs_heat.gd import GDConfig, gradient_descent
from lbfgs_heat.heat import Rod, exact_cooling_time, exact_temperature
from lbfgs_heat.lbfgs import LBFGSConfig, lbfgs
from lbfgs_heat.quadratic import Quadratic


def heat_problem_figure():
    """Left: the temperature everywhere. Middle: profiles along the rod. Right: the 30 °C question."""
    rod = Rod()
    p = heat_problem(0)
    x = torch.linspace(0, rod.length, 201)
    t = torch.linspace(0, rod.t_end, 201)
    # Every combination of 201 positions and 201 times.
    X, T = torch.meshgrid(x, t, indexing="ij")
    temp = exact_temperature(X, T, rod)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axes[0]
    im = ax.pcolormesh(T.numpy(), 100 * X.numpy(), temp.numpy(), cmap="inferno", shading="auto")
    ax.scatter(p.train.t, 100 * p.train.x, s=2, c="white", alpha=0.6, label="training points (N = 1000)")
    ax.set(xlabel="time t (s)", ylabel="position x (cm)", title="Exact temperature T(x, t)")
    ax.legend(loc="upper right", fontsize=7, markerscale=3, framealpha=0.8)
    fig.colorbar(im, ax=ax, label="°C")

    ax = axes[1]
    for time in (0, 100, 300, 600):
        ax.plot(100 * x, exact_temperature(x, torch.full_like(x, time), rod), label=f"t = {time} s")
    ax.set(xlabel="position x (cm)", ylabel="temperature (°C)", title="Profiles: ends held at 20 °C")
    ax.legend(fontsize=8)

    ax = axes[2]
    centre = exact_temperature(torch.full_like(t, rod.length / 2), t, rod)
    # The exact answer, 453.86 s.
    t_star = exact_cooling_time(30.0, rod)
    ax.plot(t, centre, color="C3", label="centre x = L/2")
    ax.axhline(30, color="gray", ls=":")
    ax.axvline(t_star, color="gray", ls=":")
    ax.annotate(f"reaches 30 °C at\nt* = {t_star:.2f} s", (t_star, 30), xytext=(200, 55), arrowprops={"arrowstyle": "->"}, fontsize=9)
    ax.set(xlabel="time t (s)", ylabel="temperature (°C)", title="The engineering question")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "e00_heat_problem.png", dpi=200)
    plt.close(fig)


def network_figure():
    """Draw the network neuron by neuron and count the parameters of each layer."""
    layers = [2, 16, 16, 1]
    # Horizontal position of each layer.
    xs = [0, 3.8, 7.6, 11.4]
    labels_in = ["t (scaled)", "x (scaled)"]  # drawn bottom to top
    fig, ax = plt.subplots(figsize=(11, 5.2))

    def ys(n):
        """Vertical positions of the n neurons of a layer, centred on zero."""
        return np.linspace(-(n - 1) / 2, (n - 1) / 2, n) * (0.42 if n > 2 else 2.2)

    # One thin line per weight: every neuron is connected to every neuron of the next layer.
    for (x0, n0), (x1, n1) in zip(zip(xs, layers), zip(xs[1:], layers[1:])):
        for y0 in ys(n0):
            for y1 in ys(n1):
                ax.plot([x0, x1], [y0, y1], color="steelblue", lw=0.35, alpha=0.45, zorder=1)

    colours = ["#f4c542", "#7fb3e0", "#7fb3e0", "#e07f7f"]
    for x, n, c in zip(xs, layers, colours):
        for y in ys(n):
            ax.add_patch(Circle((x, y), 0.17, facecolor=c, edgecolor="black", lw=0.6, zorder=2))
    for y, text in zip(ys(2), labels_in):
        ax.text(-0.35, y, text, ha="right", va="center", fontsize=11)
    ax.text(11.75, 0, "T̃  →  T = 20 + 60 T̃  (°C)", ha="left", va="center", fontsize=11)

    titles = ["input layer\n2 values", "hidden layer 1\n16 tanh neurons", "hidden layer 2\n16 tanh neurons", "output\n1 linear neuron"]
    for x, title in zip(xs, titles):
        ax.text(x, 4.0, title, ha="center", va="bottom", fontsize=9.5, weight="bold")

    counts = [
        "W₁: 16×2 = 32\nb₁: 16\n→ 48 parameters",
        "W₂: 16×16 = 256\nb₂: 16\n→ 272 parameters",
        "W₃: 1×16 = 16\nb₃: 1\n→ 17 parameters",
    ]
    for x0, x1, text in zip(xs, xs[1:], counts):
        ax.add_patch(FancyBboxPatch(((x0 + x1) / 2 - 1.3, -4.85), 2.6, 1.05, boxstyle="round,pad=0.05", facecolor="#f2f2f2", edgecolor="gray", lw=0.6))
        ax.text((x0 + x1) / 2, -4.33, text, ha="center", va="center", fontsize=9)

    ax.text(5.7, -5.45, "total: 48 + 272 + 17 = 337 parameters, stacked into one vector θ ∈ ℝ³³⁷", ha="center", fontsize=11, weight="bold")
    ax.text(5.7, 5.25, "each neuron computes  h = tanh(w·(inputs) + b);  output  T̃ = w·h + b", ha="center", fontsize=10, style="italic")
    ax.set_xlim(-2.4, 16.4)
    ax.set_ylim(-5.8, 5.7)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "e00_network.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def challenges_figure():
    """Why training is hard: (a) narrow valleys, (b) and (c) directions that curve downwards."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))

    # (a) 2D quadratic with condition number 25: GD zig-zags, L-BFGS uses curvature.
    angle = math.radians(30)
    # Rotation by 30°, so that the valley is not aligned with the axes.
    Q = torch.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    quad = Quadratic(Q @ torch.diag(torch.tensor([1.0, 25.0])) @ Q.T, torch.zeros(2))

    def path_of(run):
        """Callback that records the two coordinates at each iteration, to draw the path."""
        return lambda k, z: {"z0": z[0].item(), "z1": z[1].item()}

    start = torch.tensor([-4.0, 1.5])
    gd = gradient_descent(quad, start, GDConfig(step=quad.optimal_gd_step, grad_tol=1e-3, max_iter=1000), callback=path_of(0)).frame()
    lb = lbfgs(quad, start, LBFGSConfig(grad_tol=1e-3), callback=path_of(0)).frame()
    ax = axes[0]
    g1, g2 = np.meshgrid(np.linspace(-4.5, 4.5, 200), np.linspace(-3, 3, 200))
    A = quad.A.numpy()
    F = 0.5 * (A[0, 0] * g1**2 + 2 * A[0, 1] * g1 * g2 + A[1, 1] * g2**2)
    ax.contour(g1, g2, F, levels=np.geomspace(0.05, 120, 14), colors="gray", linewidths=0.5)
    ax.plot(gd["z0"], gd["z1"], "o-", color="C1", ms=3, lw=1, label=f"gradient descent: {len(gd) - 1} steps")
    ax.plot(lb["z0"], lb["z1"], "s-", color="C0", ms=4, lw=1.5, label=f"L-BFGS: {len(lb) - 1} steps")
    ax.plot(0, 0, "k*", ms=10)
    ax.set(title="(a) Ill-conditioning on a 2D toy problem\n(curvature 25× larger across the valley)", xlabel="θ₁", ylabel="θ₂")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="lower right")

    # (b) Eigenvalues of the real network's Hessian, at the start and after training.
    p = heat_problem(0)
    trained = lbfgs(p.obj, p.theta0, LBFGSConfig(max_evals=20_000)).x
    H0 = dense_hessian(p.obj, p.theta0)
    # eigh also returns the eigenvectors (the directions), which panel (c) needs.
    eig0, vec0 = torch.linalg.eigh(H0)
    eig1 = torch.linalg.eigvalsh(dense_hessian(p.obj, trained))
    ax = axes[1]
    for eig, label, c in ((eig0, "initial weights θ₀", "C1"), (eig1, "trained weights", "C0")):
        e = eig.flip(0).numpy()
        ax.plot(np.arange(1, len(e) + 1), e, ".", ms=3, color=c, label=label)
    ax.axhline(0, color="black", lw=0.6)
    # symlog = logarithmic for large values but linear near zero, so negative values can be shown.
    ax.set_yscale("symlog", linthresh=1e-8)
    ax.set(title="(b) Hessian eigenvalues of the network loss\n(largest first, symmetric log scale)", xlabel="eigenvalue index (of 337)", ylabel="eigenvalue λ")
    ax.legend(fontsize=8, loc="lower left")
    ax.text(255, 1e-2, "λ > 0: curved upwards\n(10⁻⁸ to 10¹: ill-conditioned)", fontsize=8, ha="center")
    ax.text(95, -3e-6, "λ < 0: curved downwards\n(non-convex)", fontsize=8, ha="center")

    # (c) The loss along the steepest and the most negatively curved directions at θ₀.
    ax = axes[2]
    s = torch.linspace(-0.6, 0.6, 121)
    for v, label, c in ((vec0[:, -1], f"top eigenvector, λ = {eig0[-1]:.2f}", "C3"), (vec0[:, 0], f"most negative, λ = {eig0[0]:.2f}", "C2")):
        # Walk a distance s from θ0 along the direction v and compute the loss each time.
        losses = [p.obj(p.theta0 + si * v)[0] for si in s]
        ax.plot(s, losses, color=c, label=label)
    ax.set(title="(c) Loss along two directions\nthrough θ₀", xlabel="distance s along the direction", ylabel="training loss L(θ₀ + s·v)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES / "e00_challenges.png", dpi=200)
    plt.close(fig)
    print(f"toy problem: GD {len(gd) - 1} steps, L-BFGS {len(lb) - 1} steps")
    print(f"θ0: λmax {eig0[-1]:.3f}, λmin {eig0[0]:.3f}, negative {(eig0 < -1e-12 * eig0[-1]).sum().item()}")
    print(f"trained: λmax {eig1[-1]:.3f}, λmin {eig1[0]:.3e}, negative {(eig1 < -1e-12 * eig1[-1]).sum().item()}")


if __name__ == "__main__":
    setup_torch(threads=4)
    heat_problem_figure()
    network_figure()
    challenges_figure()
    print("figures written to", FIGURES)
