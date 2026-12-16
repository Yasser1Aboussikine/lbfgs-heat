"""Hessian information without forming the Hessian, via Hessian-vector products."""

import torch

from .model import MSEObjective


def hessian_vector_product(obj: MSEObjective, theta: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """∇²L(θ)·v by differentiating gᵀv a second time (Pearlmutter's trick)."""
    obj.load(theta)
    loss = torch.mean((obj.model(obj.inputs) - obj.targets) ** 2)
    grads = torch.autograd.grad(loss, obj.params, create_graph=True)
    g = torch.cat([gi.reshape(-1) for gi in grads])
    hv = torch.autograd.grad(g @ v, obj.params)
    return torch.cat([h.reshape(-1) for h in hv])


def largest_hessian_eigenvalue(obj: MSEObjective, theta: torch.Tensor, iters: int = 300, tol: float = 1e-8, seed: int = 0) -> float:
    """Dominant eigenvalue of ∇²L(θ) by power iteration (largest in magnitude; returned with its sign).

    It sets the GD stability limit: on the local quadratic model, GD with a fixed step α
    is stable only if α < 2/λ_max.
    """
    v = torch.randn(theta.numel(), generator=torch.Generator().manual_seed(seed))
    v /= v.norm()
    eigenvalue = 0.0
    for _ in range(iters):
        hv = hessian_vector_product(obj, theta, v)
        new_eigenvalue = (v @ hv).item()  # Rayleigh quotient
        v = hv / hv.norm()
        if abs(new_eigenvalue - eigenvalue) <= tol * abs(new_eigenvalue):
            return new_eigenvalue
        eigenvalue = new_eigenvalue
    return eigenvalue
