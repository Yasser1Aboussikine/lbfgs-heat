import pytest
import torch

from lbfgs_heat import setup_torch

setup_torch()


def rosenbrock(z: torch.Tensor) -> tuple[float, torch.Tensor]:
    a, b = z[0], z[1]
    f = (1 - a) ** 2 + 100 * (b - a**2) ** 2
    grad = torch.stack([-2 * (1 - a) - 400 * a * (b - a**2), 200 * (b - a**2)])
    return f.item(), grad


@pytest.fixture
def heat_objective():
    from lbfgs_heat.heat import make_splits
    from lbfgs_heat.model import MSEObjective, make_mlp

    train, *_ = make_splits(n_train=200, seed=0)
    return MSEObjective(make_mlp(seed=0), train.inputs, train.targets)
