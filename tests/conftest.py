# pytest reads this file before the tests. It holds what several test files share.
import pytest
import torch

from lbfgs_heat import setup_torch

# Double precision for all the tests, exactly as in the experiments.
setup_torch()


def rosenbrock(z: torch.Tensor) -> tuple[float, torch.Tensor]:
    """Classic test function: a long curved valley with its minimum at (1, 1). Returns (f, gradient)."""
    # The gradient is written by hand, so this test does not depend on automatic differentiation.
    a, b = z[0], z[1]
    f = (1 - a) ** 2 + 100 * (b - a**2) ** 2
    grad = torch.stack([-2 * (1 - a) - 400 * a * (b - a**2), 200 * (b - a**2)])
    return f.item(), grad


# A fixture: any test with an argument called `heat_objective` receives what this function returns.
@pytest.fixture
def heat_objective():
    """The real training loss, with 200 points instead of 1000 so that the tests stay fast."""
    from lbfgs_heat.heat import make_splits
    from lbfgs_heat.model import MSEObjective, make_mlp

    train, *_ = make_splits(n_train=200, seed=0)
    return MSEObjective(make_mlp(seed=0), train.inputs, train.targets)
