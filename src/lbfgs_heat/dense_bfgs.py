"""Explicit BFGS inverse-Hessian matrix, used only to verify the two-loop recursion."""

import torch


def dense_inverse_hessian(S: list[torch.Tensor], Y: list[torch.Tensor]) -> torch.Tensor:
    """Apply the BFGS update H₊ = (I − ρsyᵀ) H (I − ρysᵀ) + ρssᵀ, ρ = 1/(yᵀs), for each pair
    (oldest first), starting from H0 = γI with γ taken from the newest pair.
    """
    n = S[0].numel()
    eye = torch.eye(n)
    H = (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) * eye
    for s, y in zip(S, Y):
        rho = 1.0 / (y @ s)
        V = eye - rho * torch.outer(y, s)
        H = V.T @ H @ V + rho * torch.outer(s, s)
    return H
