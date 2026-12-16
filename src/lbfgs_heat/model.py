"""The neural network and its training loss written as a function of one flat vector θ.

The optimisers only ever see f(θ) -> (loss, gradient). PyTorch is used for the network
and for automatic differentiation, never for the optimisation itself.
"""

import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters


def make_mlp(widths: tuple[int, ...] = (2, 16, 16, 1), seed: int = 0) -> nn.Sequential:
    """Fully connected tanh network with Xavier-initialised weights and zero biases."""
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    for i, (n_in, n_out) in enumerate(zip(widths[:-1], widths[1:])):
        linear = nn.Linear(n_in, n_out)
        nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if i < len(widths) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class MSEObjective:
    """Full-batch mean squared error L(θ) = (1/N) Σ (ŷ_i - y_i)²."""

    def __init__(self, model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor):
        self.model = model
        self.inputs = inputs
        self.targets = targets
        self.params = list(model.parameters())

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.params)

    def initial_point(self) -> torch.Tensor:
        return parameters_to_vector(self.params).detach().clone()

    def load(self, theta: torch.Tensor) -> None:
        """Copy θ into the network's weights."""
        vector_to_parameters(theta.detach().clone(), self.params)

    def __call__(self, theta: torch.Tensor) -> tuple[float, torch.Tensor]:
        self.load(theta)
        loss = torch.mean((self.model(self.inputs) - self.targets) ** 2)
        grads = torch.autograd.grad(loss, self.params)
        return loss.item(), torch.cat([g.reshape(-1) for g in grads])

    def predict(self, theta: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        self.load(theta)
        with torch.no_grad():
            return self.model(inputs)


class MiniBatchObjective(MSEObjective):
    """Same loss, but every call uses a fresh random batch: a noisy estimate of L and ∇L.

    Used to show why L-BFGS needs exact (full-batch) gradients: y = g_{k+1} − g_k then mixes
    curvature with sampling noise.
    """

    def __init__(self, model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor, batch_size: int, seed: int = 0):
        super().__init__(model, inputs, targets)
        self.all_inputs, self.all_targets = inputs, targets
        self.batch_size = batch_size
        self.gen = torch.Generator().manual_seed(seed)

    def __call__(self, theta: torch.Tensor) -> tuple[float, torch.Tensor]:
        batch = torch.randperm(len(self.all_inputs), generator=self.gen)[: self.batch_size]
        self.inputs, self.targets = self.all_inputs[batch], self.all_targets[batch]
        return super().__call__(theta)
