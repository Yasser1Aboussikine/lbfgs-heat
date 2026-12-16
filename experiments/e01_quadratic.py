"""E01: verification on f(z) = ½zᵀAz − bᵀz. How does the iteration count grow with the condition number κ?

Run:  uv run python experiments/e01_quadratic.py
"""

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
GRAD_TOL = 1e-6
MAX_EVALS = 200_000


def methods(problem: Quadratic) -> dict:
    return {
        "GD (optimal step)": lambda z0: gradient_descent(
            problem, z0, GDConfig(step=problem.optimal_gd_step, grad_tol=GRAD_TOL, max_evals=MAX_EVALS)),
        "GD + Armijo": lambda z0: gradient_descent(
            problem, z0, GDConfig(step=1.0, line_search="armijo", grad_tol=GRAD_TOL, max_evals=MAX_EVALS)),
        **{f"L-BFGS m={m}": (lambda z0, m=m: lbfgs(
            problem, z0, LBFGSConfig(memory=m, grad_tol=GRAD_TOL, max_evals=MAX_EVALS))) for m in (5, 10, 20)},
    }


def main():
    setup_torch()
    rows = []
    for kappa in KAPPAS:
        problem = Quadratic.random(N, kappa, seed=0)
        z_star = problem.minimizer()
        for name, run in methods(problem).items():
            result = run(torch.zeros(N))
            rows.append({
                "kappa": kappa, "method": name, "status": result.status, "iterations": result.n_iter,
                "n_evals": result.n_evals, "error": (result.x - z_star).norm().item(), "seconds": result.seconds,
            })
            print(rows[-1])

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "e01_quadratic.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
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
