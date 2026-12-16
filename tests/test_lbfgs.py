import math
from collections import deque

import numpy as np
import pytest
import scipy.optimize
import torch
from conftest import rosenbrock

from lbfgs_heat.dense_bfgs import dense_inverse_hessian
from lbfgs_heat.gd import GDConfig, gradient_descent
from lbfgs_heat.lbfgs import LBFGSConfig, lbfgs, two_loop
from lbfgs_heat.quadratic import Quadratic


@pytest.mark.parametrize("m", [1, 3, 10])
def test_two_loop_matches_dense_bfgs(m):
    # Curvature pairs from a real SPD matrix, so every sᵀy > 0.
    gen = torch.Generator().manual_seed(1)
    n = 30
    A = Quadratic.random(n, 1e3, seed=1).A
    S = [torch.randn(n, generator=gen) for _ in range(m)]
    Y = [A @ s for s in S]
    g = torch.randn(n, generator=gen)

    fast = two_loop(g, deque(S), deque(Y))
    dense = dense_inverse_hessian(S, Y) @ g
    assert torch.allclose(fast, dense, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kappa", [10, 1e2, 1e3])
def test_lbfgs_solves_quadratic(kappa):
    # For large κ the loss stops changing (at round-off level) before ‖g‖ reaches the tolerance,
    # so "stalled" is an acceptable stop as long as the minimiser is found.
    problem = Quadratic.random(100, kappa, seed=0)
    result = lbfgs(problem, torch.zeros(100), LBFGSConfig(memory=10, grad_tol=1e-6))
    assert result.status in {"converged", "stalled"}
    assert torch.allclose(result.x, problem.minimizer(), atol=1e-5)


def test_quadratic_cost_agrees_with_scipy():
    problem = Quadratic.random(100, 1e3, seed=0)
    ours = lbfgs(problem, torch.zeros(100), LBFGSConfig(memory=10, grad_tol=1e-5))
    ref = scipy.optimize.minimize(
        lambda z: (problem(torch.tensor(z))[0], problem(torch.tensor(z))[1].numpy()),
        np.zeros(100), jac=True, method="L-BFGS-B",
        options={"maxcor": 10, "gtol": 1e-5, "ftol": 0, "maxiter": 10_000},
    )
    assert abs(ours.n_iter - ref.nit) <= 0.25 * ref.nit


def test_gd_matches_theoretical_rate():
    # With α = 2/(λmin+λmax), ‖z_k − z*‖ ≤ ((κ−1)/(κ+1))^k ‖z_0 − z*‖.
    problem = Quadratic.random(50, 100, seed=0)
    z_star = problem.minimizer()
    k = 200
    result = gradient_descent(problem, torch.zeros(50), GDConfig(step=problem.optimal_gd_step, max_iter=k, grad_tol=0))
    bound = problem.gd_contraction**k * z_star.norm()
    assert (result.x - z_star).norm() <= bound * (1 + 1e-8)


def test_rosenbrock_agrees_with_scipy():
    x0 = torch.tensor([-1.2, 1.0])
    ours = lbfgs(rosenbrock, x0, LBFGSConfig(memory=10, grad_tol=1e-8))
    ref = scipy.optimize.minimize(
        lambda z: (rosenbrock(torch.tensor(z))[0], rosenbrock(torch.tensor(z))[1].numpy()),
        x0.numpy(), jac=True, method="L-BFGS-B", options={"gtol": 1e-8},
    )
    assert ours.status == "converged"
    assert torch.allclose(ours.x, torch.ones(2), atol=1e-6)
    assert ours.n_evals <= 3 * ref.nfev  # similar cost, not necessarily identical


def test_curvature_safeguard_on_nonconvex_function():
    # Σ z⁴/4 − z²/2 is concave near 0, so some steps give sᵀy < 0.
    def double_well(z):
        return (z**4 / 4 - z**2 / 2).sum().item(), z**3 - z

    z0 = 0.3 * torch.randn(50, generator=torch.Generator().manual_seed(0))
    guarded = lbfgs(double_well, z0, LBFGSConfig(line_search="armijo"))
    unguarded = lbfgs(double_well, z0, LBFGSConfig(line_search="armijo", curvature_guard=False, restarts=False))
    assert guarded.status == "converged" and math.isclose(guarded.f, -50 / 4, rel_tol=1e-9)
    assert unguarded.status == "line_search_failed" and unguarded.f > -50 / 4 + 1


def test_heat_training_reduces_loss(heat_objective):
    theta0 = heat_objective.initial_point()
    f0, _ = heat_objective(theta0)
    result = lbfgs(heat_objective, theta0, LBFGSConfig(max_evals=300))
    assert result.f < 1e-2 * f0
    assert all(row["stored"] for row in result.history[1:]), "Wolfe steps should always give sᵀy > 0"
