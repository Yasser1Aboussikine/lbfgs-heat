"""Explicit BFGS inverse-Hessian matrix, used only to verify the two-loop recursion."""

# This is BFGS the way it is written in the textbook, with the full n×n matrix. The training never
# uses it. It exists so that a test can check that two_loop(g) gives the same vector as H @ g, which
# proves that our two-loop recursion really is BFGS restricted to the last m pairs.
import torch


def dense_inverse_hessian(S: list[torch.Tensor], Y: list[torch.Tensor]) -> torch.Tensor:
    """Apply the BFGS update H₊ = (I − ρsyᵀ) H (I − ρysᵀ) + ρssᵀ, ρ = 1/(yᵀs), for each pair
    (oldest first), starting from H0 = γI with γ taken from the newest pair.
    """
    # Number of unknowns.
    n = S[0].numel()
    eye = torch.eye(n)
    # Same starting matrix as in two_loop: H0 = γI, with γ = sᵀy / yᵀy from the newest pair.
    H = (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) * eye
    # Apply one BFGS update per pair, from the oldest to the newest, as BFGS would have done.
    for s, y in zip(S, Y):
        rho = 1.0 / (y @ s)
        # torch.outer(y, s) is the n×n matrix y·sᵀ.
        # V here is (I - ρ·y·sᵀ), the RIGHT factor of the formula. Its transpose is the left factor.
        V = eye - rho * torch.outer(y, s)
        # The first part keeps the old information except along the latest move. The second part, ρ·s·sᵀ,
        # writes in what was just measured. The result satisfies the secant equation H·y = s.
        H = V.T @ H @ V + rho * torch.outer(s, s)
    return H
