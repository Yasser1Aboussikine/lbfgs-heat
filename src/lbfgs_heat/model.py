"""The neural network and its training loss written as a function of one flat vector θ.

The optimisers only ever see f(θ) -> (loss, gradient). PyTorch is used for the network
and for automatic differentiation, never for the optimisation itself.
"""

# The loss is L(θ) = average over the N training points of (network(x_i, t_i) - y_i)².
# θ is the flat list of all 337 weights and biases:
#     layer 1:  2 → 16   16×2  + 16 = 48
#     layer 2: 16 → 16   16×16 + 16 = 272
#     layer 3: 16 → 1     1×16 + 1  = 17
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters


def make_mlp(widths: tuple[int, ...] = (2, 16, 16, 1), seed: int = 0) -> nn.Sequential:
    """Fully connected tanh network with Xavier-initialised weights and zero biases."""
    # Same seed = same starting weights, so every method can start from exactly the same point.
    torch.manual_seed(seed)
    # Build the list of layers one after the other: linear, tanh, linear, tanh, linear.
    layers: list[nn.Module] = []
    # zip(widths[:-1], widths[1:]) gives the pairs (2, 16), (16, 16), (16, 1).
    for i, (n_in, n_out) in enumerate(zip(widths[:-1], widths[1:])):
        # Computes W·h + b, with W of size n_out × n_in.
        linear = nn.Linear(n_in, n_out)
        # Xavier: random weights with variance 2 / (n_in + n_out). It keeps the signals at a reasonable size
        # from layer to layer, so that tanh does not saturate at the start.
        nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        # tanh after each hidden layer but not after the last one: the output can then take any value.
        # tanh is smooth, which L-BFGS needs because it compares gradients at neighbouring points.
        if i < len(widths) - 2:
            layers.append(nn.Tanh())
    # Sequential applies the layers in order.
    return nn.Sequential(*layers)


class MSEObjective:
    """Full-batch mean squared error L(θ) = (1/N) Σ (ŷ_i - y_i)²."""

    def __init__(self, model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor):
        self.model = model
        self.inputs = inputs
        self.targets = targets
        # W1, b1, W2, b2, W3, b3, always in this order.
        self.params = list(model.parameters())

    @property
    def n_params(self) -> int:
        """Total number of weights and biases (337 for the default network)."""
        return sum(p.numel() for p in self.params)

    def initial_point(self) -> torch.Tensor:
        """The starting weights θ0 as one flat vector (a copy, independent of the network)."""
        return parameters_to_vector(self.params).detach().clone()

    def load(self, theta: torch.Tensor) -> None:
        """Copy θ into the network's weights."""
        # The inverse of "flatten": cuts θ into pieces and puts them back in W1, b1, W2, ...
        vector_to_parameters(theta.detach().clone(), self.params)

    def __call__(self, theta: torch.Tensor) -> tuple[float, torch.Tensor]:
        """Evaluate the objective: returns (loss, gradient). This is ONE gradient evaluation, our cost unit."""
        self.load(theta)
        # Forward pass: compute all the predictions (full batch = all the training points at once), then the
        # average squared error.
        loss = torch.mean((self.model(self.inputs) - self.targets) ** 2)
        # Backward pass (backpropagation): the derivative of the loss with respect to every weight.
        grads = torch.autograd.grad(loss, self.params)
        # One flat gradient vector, in the same order as θ.
        return loss.item(), torch.cat([g.reshape(-1) for g in grads])

    def predict(self, theta: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        """Network output (still scaled) for the weights θ at the given inputs."""
        self.load(theta)
        # No gradient is needed here, so do not record the operations. It is faster.
        with torch.no_grad():
            return self.model(inputs)


class MiniBatchObjective(MSEObjective):
    """Same loss, but every call uses a fresh random batch: a noisy estimate of L and ∇L.

    Used to show why L-BFGS needs exact (full-batch) gradients: y = g_{k+1} − g_k then mixes
    curvature with sampling noise.
    """

    def __init__(self, model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor, batch_size: int, seed: int = 0):
        # Reuse everything from MSEObjective. Only the way the points are chosen changes.
        super().__init__(model, inputs, targets)
        self.all_inputs, self.all_targets = inputs, targets
        self.batch_size = batch_size
        self.gen = torch.Generator().manual_seed(seed)

    def __call__(self, theta: torch.Tensor) -> tuple[float, torch.Tensor]:
        # Shuffle the indices 0..N-1 and keep the first `batch_size`: a random batch without repetition.
        # Two successive calls use different points, so even at the same θ the loss and gradient differ.
        batch = torch.randperm(len(self.all_inputs), generator=self.gen)[: self.batch_size]
        self.inputs, self.targets = self.all_inputs[batch], self.all_targets[batch]
        # Same computation as the full-batch loss, but on the chosen points only.
        return super().__call__(theta)
