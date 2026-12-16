"""Convex quadratic test problem f(z) = ½ zᵀAz − bᵀz with a chosen condition number."""

import math

import torch


class Quadratic:
    def __init__(self, A: torch.Tensor, b: torch.Tensor):
        self.A = A
        self.b = b
        eigenvalues = torch.linalg.eigvalsh(A)
        self.lambda_min = eigenvalues[0].item()
        self.lambda_max = eigenvalues[-1].item()

    @classmethod
    def random(cls, n: int, condition_number: float, seed: int = 0) -> "Quadratic":
        """A = Q·diag(λ)·Qᵀ with λ log-spaced in [1, κ] and Q a random orthogonal matrix."""
        gen = torch.Generator().manual_seed(seed)
        Q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen))
        eigenvalues = torch.logspace(0, math.log10(condition_number), n)
        A = Q @ torch.diag(eigenvalues) @ Q.T
        A = 0.5 * (A + A.T)  # remove round-off asymmetry
        return cls(A, torch.randn(n, generator=gen))

    @property
    def condition_number(self) -> float:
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
        return torch.linalg.solve(self.A, self.b)

    def __call__(self, z: torch.Tensor) -> tuple[float, torch.Tensor]:
        Az = self.A @ z
        return (0.5 * z @ Az - self.b @ z).item(), Az - self.b
