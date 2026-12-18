"""Convex quadratic test problem f(z) = ½ zᵀAz − bᵀz with a chosen condition number."""

# Why this test problem: the Hessian of f is the constant matrix A, the exact minimiser is known, and
# we choose the condition number κ. Theory predicts the speed of gradient descent here, so it is the
# right place to check that our code is correct before using it on the network.
import math

import torch


class Quadratic:
    def __init__(self, A: torch.Tensor, b: torch.Tensor):
        self.A = A
        self.b = b
        # Sorted from smallest to largest. They are the curvatures of the bowl along its axes.
        eigenvalues = torch.linalg.eigvalsh(A)
        self.lambda_min = eigenvalues[0].item()
        self.lambda_max = eigenvalues[-1].item()

    @classmethod
    def random(cls, n: int, condition_number: float, seed: int = 0) -> "Quadratic":
        """A = Q·diag(λ)·Qᵀ with λ log-spaced in [1, κ] and Q a random orthogonal matrix."""
        # Private random generator: the same seed always gives the same problem.
        gen = torch.Generator().manual_seed(seed)
        # The QR factorisation of a random matrix gives a random rotation Q. It tilts the axes of the bowl so
        # that they are not aligned with the coordinates.
        Q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen))
        # Curvatures from 1 to κ, evenly spaced on a log scale.
        eigenvalues = torch.logspace(0, math.log10(condition_number), n)
        # Symmetric and positive definite by construction: one single minimum.
        A = Q @ torch.diag(eigenvalues) @ Q.T
        A = 0.5 * (A + A.T)  # remove round-off asymmetry
        # b only moves the minimum away from the origin.
        return cls(A, torch.randn(n, generator=gen))

    @property
    def condition_number(self) -> float:
        """κ = λmax / λmin: 1 for a round bowl, large for a narrow valley."""
        return self.lambda_max / self.lambda_min

    @property
    def optimal_gd_step(self) -> float:
        """Fixed GD step 2/(λmin+λmax) that gives the fastest guaranteed contraction."""
        return 2 / (self.lambda_min + self.lambda_max)

    @property
    def gd_contraction(self) -> float:
        """Theoretical GD error reduction per iteration with the optimal step: (κ−1)/(κ+1)."""
        kappa = self.condition_number
        return (kappa - 1) / (kappa + 1)

    def minimizer(self) -> torch.Tensor:
        """Exact minimiser: the gradient A·z - b is zero when A·z = b, a linear system."""
        return torch.linalg.solve(self.A, self.b)

    def __call__(self, z: torch.Tensor) -> tuple[float, torch.Tensor]:
        """Returns (f(z), gradient). Same interface as the network loss, so the optimisers accept both."""
        # Computed once and used for both the value and the gradient.
        Az = self.A @ z
        return (0.5 * z @ Az - self.b @ z).item(), Az - self.b
