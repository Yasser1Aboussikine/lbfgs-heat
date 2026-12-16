import math

import pytest
import torch
from conftest import rosenbrock

from lbfgs_heat.heat import Rod, exact_cooling_time, exact_temperature, make_splits
from lbfgs_heat.linesearch import armijo_backtracking, strong_wolfe


@pytest.mark.parametrize("step", [1e-3, 1.0, 50.0])
def test_strong_wolfe_conditions_hold(step):
    x = torch.tensor([-1.2, 1.0])
    fx, gx = rosenbrock(x)
    p = -gx
    c1, c2 = 1e-4, 0.9
    res = strong_wolfe(rosenbrock, x, fx, gx, p, step=step, c1=c1, c2=c2)
    assert res.ok
    assert res.f <= fx + c1 * res.step * (gx @ p)
    assert abs(res.g @ p) <= c2 * abs(gx @ p)


def test_armijo_condition_holds():
    x = torch.tensor([-1.2, 1.0])
    fx, gx = rosenbrock(x)
    res = armijo_backtracking(rosenbrock, x, fx, gx, -gx, step=1.0)
    assert res.ok
    assert res.f <= fx + 1e-4 * res.step * (gx @ -gx)


def test_autograd_gradient_matches_finite_differences(heat_objective):
    theta = heat_objective.initial_point()
    _, grad = heat_objective(theta)
    h = 1e-6
    for i in torch.randperm(len(theta), generator=torch.Generator().manual_seed(0))[:20]:
        e = torch.zeros_like(theta)
        e[i] = h
        fd = (heat_objective(theta + e)[0] - heat_objective(theta - e)[0]) / (2 * h)
        assert math.isclose(fd, grad[i].item(), rel_tol=1e-5, abs_tol=1e-9)


def test_hessian_vector_product_and_power_iteration(heat_objective):
    from lbfgs_heat.curvature import hessian_vector_product, largest_hessian_eigenvalue

    theta = heat_objective.initial_point()
    v = torch.randn(len(theta), generator=torch.Generator().manual_seed(0))
    h = 1e-6
    fd = (heat_objective(theta + h * v)[1] - heat_objective(theta - h * v)[1]) / (2 * h)
    assert torch.allclose(hessian_vector_product(heat_objective, theta, v), fd, rtol=1e-6, atol=1e-8)

    # Power iteration should match a full eigen-decomposition of the 337×337 Hessian.
    H = torch.stack([hessian_vector_product(heat_objective, theta, e) for e in torch.eye(len(theta))])
    eigenvalues = torch.linalg.eigvalsh(0.5 * (H + H.T))
    dominant = eigenvalues[eigenvalues.abs().argmax()].item()
    assert math.isclose(largest_hessian_eigenvalue(heat_objective, theta, iters=2000, tol=1e-12), dominant, rel_tol=1e-4)


def test_exact_solution_satisfies_conditions():
    rod = Rod()
    t = torch.linspace(0, rod.t_end, 7)
    assert torch.allclose(exact_temperature(torch.zeros(7), t, rod), torch.full((7,), 20.0))
    assert torch.allclose(exact_temperature(torch.full((7,), rod.length), t, rod), torch.full((7,), 20.0), atol=1e-12)
    assert math.isclose(exact_cooling_time(30.0, rod), 453.9, abs_tol=0.1)


def test_network_size_and_data_shapes(heat_objective):
    assert heat_objective.n_params == 337
    train, val, test, _ = make_splits()
    assert train.inputs.shape == (1000, 2) and val.inputs.shape == (200, 2) and test.inputs.shape == (101 * 61, 2)
    assert train.inputs.abs().max() <= 1
