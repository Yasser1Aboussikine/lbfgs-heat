# What these tests prove:
#   1. the steps returned by the line searches really satisfy the conditions that they promise
#   2. the gradient and the Hessian products are right (compared with finite differences)
#   3. the exact solution respects its boundary conditions and the 453.9 s answer
#   4. the network has 337 parameters and the data sets have the expected sizes
import math

import pytest
import torch
from conftest import rosenbrock

from lbfgs_heat.heat import Rod, exact_cooling_time, exact_temperature, make_splits
from lbfgs_heat.linesearch import armijo_backtracking, strong_wolfe


# First trial far too short, normal, and far too long: the line search must cope with all three.
@pytest.mark.parametrize("step", [1e-3, 1.0, 50.0])
def test_strong_wolfe_conditions_hold(step):
    """Check both Wolfe inequalities directly on the returned step."""
    x = torch.tensor([-1.2, 1.0])
    fx, gx = rosenbrock(x)
    p = -gx
    # Same constants as in the real runs.
    c1, c2 = 1e-4, 0.9
    res = strong_wolfe(rosenbrock, x, fx, gx, p, step=step, c1=c1, c2=c2)
    assert res.ok
    # Condition 1: the loss has decreased enough.
    assert res.f <= fx + c1 * res.step * (gx @ p)
    # Condition 2: the slope along p has become flat enough.
    assert abs(res.g @ p) <= c2 * abs(gx @ p)


def test_armijo_condition_holds():
    """Same idea for the simple halving search, which promises only the first condition."""
    x = torch.tensor([-1.2, 1.0])
    fx, gx = rosenbrock(x)
    res = armijo_backtracking(rosenbrock, x, fx, gx, -gx, step=1.0)
    assert res.ok
    assert res.f <= fx + 1e-4 * res.step * (gx @ -gx)


def test_autograd_gradient_matches_finite_differences(heat_objective):
    """Compare backpropagation with (L(θ+h) - L(θ-h)) / 2h on 20 weights chosen at random."""
    theta = heat_objective.initial_point()
    _, grad = heat_objective(theta)
    h = 1e-6
    for i in torch.randperm(len(theta), generator=torch.Generator().manual_seed(0))[:20]:
        # Change one single weight by ±h and look at how the loss reacts.
        e = torch.zeros_like(theta)
        e[i] = h
        fd = (heat_objective(theta + e)[0] - heat_objective(theta - e)[0]) / (2 * h)
        assert math.isclose(fd, grad[i].item(), rel_tol=1e-5, abs_tol=1e-9)


def test_hessian_vector_product_and_power_iteration(heat_objective):
    """Check the curvature tools used in the report against two independent computations."""
    from lbfgs_heat.curvature import hessian_vector_product, largest_hessian_eigenvalue

    theta = heat_objective.initial_point()
    v = torch.randn(len(theta), generator=torch.Generator().manual_seed(0))
    h = 1e-6
    # [1] is the gradient: the change of the gradient along v is the Hessian times v.
    fd = (heat_objective(theta + h * v)[1] - heat_objective(theta - h * v)[1]) / (2 * h)
    assert torch.allclose(hessian_vector_product(heat_objective, theta, v), fd, rtol=1e-6, atol=1e-8)

    # Power iteration should match a full eigen-decomposition of the 337×337 Hessian.
    H = torch.stack([hessian_vector_product(heat_objective, theta, e) for e in torch.eye(len(theta))])
    eigenvalues = torch.linalg.eigvalsh(0.5 * (H + H.T))
    # The eigenvalue with the largest absolute value, which is the one that power iteration finds.
    dominant = eigenvalues[eigenvalues.abs().argmax()].item()
    assert math.isclose(largest_hessian_eigenvalue(heat_objective, theta, iters=2000, tol=1e-12), dominant, rel_tol=1e-4)


def test_exact_solution_satisfies_conditions():
    """Both ends stay at 20 °C at all times, and the centre reaches 30 °C at 453.9 s."""
    rod = Rod()
    t = torch.linspace(0, rod.t_end, 7)
    assert torch.allclose(exact_temperature(torch.zeros(7), t, rod), torch.full((7,), 20.0))
    assert torch.allclose(exact_temperature(torch.full((7,), rod.length), t, rod), torch.full((7,), 20.0), atol=1e-12)
    assert math.isclose(exact_cooling_time(30.0, rod), 453.9, abs_tol=0.1)


def test_network_size_and_data_shapes(heat_objective):
    """337 parameters, 1000 / 200 / 6161 points, and inputs scaled to [-1, 1]."""
    assert heat_objective.n_params == 337
    train, val, test, _ = make_splits()
    assert train.inputs.shape == (1000, 2) and val.inputs.shape == (200, 2) and test.inputs.shape == (101 * 61, 2)
    assert train.inputs.abs().max() <= 1
