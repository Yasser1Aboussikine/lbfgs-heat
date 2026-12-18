"""E01: verification on f(z) = ½zᵀAz − bᵀz. How does the iteration count grow with the condition number κ?

Run:  uv run python experiments/e01_quadratic.py
"""

# Why start with a quadratic: the exact answer is known and the theory predicts how GD behaves, so a
# mistake in the code would be visible here. Prediction: GD needs a number of steps proportional to
# κ, while L-BFGS grows much more slowly.
import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import FIGURES, RESULTS
from lbfgs_heat import setup_torch
from lbfgs_heat.gd import GDConfig, gradient_descent
from lbfgs_heat.lbfgs import LBFGSConfig, lbfgs
from lbfgs_heat.quadratic import Quadratic

N = 337  # same number of unknowns as the network
KAPPAS = [1e1, 1e2, 1e3, 1e4]
# Same stopping rule for all the methods.
GRAD_TOL = 1e-6
# High limit, because GD needs about 69 000 evaluations at κ = 10⁴.
MAX_EVALS = 200_000


def methods(problem: Quadratic) -> dict:
    """Name -> function that runs this method from z0. All of them solve the same problem."""
    return {
        # the best possible fixed step, 2/(λmin+λmax): GD gets every advantage
        "GD (optimal step)": lambda z0: gradient_descent(
            problem, z0, GDConfig(step=problem.optimal_gd_step, grad_tol=GRAD_TOL, max_evals=MAX_EVALS)),
        # same direction, but the step is chosen by a line search
        "GD + Armijo": lambda z0: gradient_descent(
            problem, z0, GDConfig(step=1.0, line_search="armijo", grad_tol=GRAD_TOL, max_evals=MAX_EVALS)),
        # `m=m` freezes the value of m in each small function. Without it all three would use m = 20.
        **{f"L-BFGS m={m}": (lambda z0, m=m: lbfgs(
            problem, z0, LBFGSConfig(memory=m, grad_tol=GRAD_TOL, max_evals=MAX_EVALS))) for m in (5, 10, 20)},
    }


def main():
    """Solve the four problems with the five methods, save the table and draw the figure."""
    setup_torch()
    rows = []
    # One problem per condition number, always started from zero.
    for kappa in KAPPAS:
        problem = Quadratic.random(N, kappa, seed=0)
        z_star = problem.minimizer()
        for name, run in methods(problem).items():
            result = run(torch.zeros(N))
            rows.append({
                "kappa": kappa, "method": name, "status": result.status, "iterations": result.n_iter,
                # the true error can be computed because the exact minimiser is known
                "n_evals": result.n_evals, "error": (result.x - z_star).norm().item(), "seconds": result.seconds,
            })
            print(rows[-1])

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "e01_quadratic.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    # On log-log axes a cost proportional to κ is a straight line of slope 1 (the dotted line).
    for name, group in table.groupby("method", sort=False):
        ax.loglog(group["kappa"], group["n_evals"], "o-", label=name)
    ax.loglog(KAPPAS, [k for k in KAPPAS], "k:", label="∝ κ (GD theory)")
    ax.set_xlabel("condition number κ")
    ax.set_ylabel(f"gradient evaluations to ‖∇f‖ < {GRAD_TOL:g}")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "e01_quadratic.png", dpi=200)


if __name__ == "__main__":
    main()
