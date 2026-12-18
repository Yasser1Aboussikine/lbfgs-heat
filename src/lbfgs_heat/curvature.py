"""Hessian information without forming the Hessian, via Hessian-vector products."""

# The Hessian is the matrix of second derivatives of the loss (337×337 for our network). Its
# eigenvalues are the curvatures of the loss along its principal directions:
#   large eigenvalue      steep wall, only small steps are safe
#   eigenvalue near zero  flat direction, progress is slow
#   negative eigenvalue   the loss curves downwards (the problem is not convex)
# L-BFGS never uses this file. It only serves to analyse the problem in the report.
import torch

from .model import MSEObjective


def hessian_vector_product(obj: MSEObjective, theta: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """∇²L(θ)·v by differentiating gᵀv a second time (Pearlmutter's trick)."""
    # Put the weights θ in the network, then compute the loss as usual.
    obj.load(theta)
    loss = torch.mean((obj.model(obj.inputs) - obj.targets) ** 2)
    # create_graph=True keeps the record of how the gradient itself was computed, which is what allows
    # us to differentiate it a second time.
    grads = torch.autograd.grad(loss, obj.params, create_graph=True)
    # One flat vector instead of one block per layer.
    g = torch.cat([gi.reshape(-1) for gi in grads])
    # gᵀv is a single number, and its gradient is exactly (∇²L)·v. No matrix is formed.
    hv = torch.autograd.grad(g @ v, obj.params)
    return torch.cat([h.reshape(-1) for h in hv])


def dense_hessian(obj: MSEObjective, theta: torch.Tensor) -> torch.Tensor:
    """Full n×n Hessian, one Hessian-vector product per column. Only sensible for small n (here 337)."""
    # Multiplying a matrix by the j-th unit vector e returns its j-th column.
    columns = [hessian_vector_product(obj, theta, e) for e in torch.eye(theta.numel(), dtype=theta.dtype)]
    # stack puts them as rows, which makes no difference because the Hessian is symmetric.
    H = torch.stack(columns)
    # Average with the transpose to remove the small asymmetry left by round-off.
    return 0.5 * (H + H.T)


def hessian_spectrum_summary(obj: MSEObjective, theta: torch.Tensor) -> dict:
    """Extreme eigenvalues and condition number of ∇²L(θ).

    The network has near-flat directions (eigenvalues ≈ 0), so the condition number is taken over
    eigenvalues above 1e-12·λ_max. Negative eigenvalues show the loss is not locally convex there.
    """
    # eigvalsh is for symmetric matrices and returns the eigenvalues from smallest to largest.
    eigenvalues = torch.linalg.eigvalsh(dense_hessian(obj, theta))
    lam_max = eigenvalues[-1].item()
    # Anything below 1e-12·λ_max is round-off, not a real curvature.
    positive = eigenvalues[eigenvalues > 1e-12 * lam_max]
    return {
        # steepest curvature: it limits the step size of gradient descent
        "lambda_max": lam_max,
        # flattest direction that can still be measured
        "lambda_min_positive": positive[0].item(),
        # most negative (or smallest) eigenvalue
        "lambda_min": eigenvalues[0].item(),
        # number of directions in which the loss curves downwards
        "n_negative": int((eigenvalues < -1e-12 * lam_max).sum()),
        # κ = largest / smallest curvature. The larger it is, the narrower the valley.
        "condition_number": lam_max / positive[0].item(),
    }


def largest_hessian_eigenvalue(obj: MSEObjective, theta: torch.Tensor, iters: int = 300, tol: float = 1e-8, seed: int = 0) -> float:
    """Dominant eigenvalue of ∇²L(θ) by power iteration (largest in magnitude; returned with its sign).

    It sets the GD stability limit: on the local quadratic model, GD with a fixed step α
    is stable only if α < 2/λ_max.
    """
    # Start from a random direction (fixed seed, so the result is reproducible) of length 1.
    v = torch.randn(theta.numel(), generator=torch.Generator().manual_seed(seed))
    v /= v.norm()
    eigenvalue = 0.0
    # Multiplying by the Hessian stretches v most along the eigenvector with the largest |λ|.
    # Repeating it makes v turn towards that eigenvector.
    for _ in range(iters):
        hv = hessian_vector_product(obj, theta, v)
        # vᵀHv for a vector of length 1: the curvature of the loss in the direction v.
        new_eigenvalue = (v @ hv).item()  # Rayleigh quotient
        # Back to length 1, otherwise the numbers would grow or shrink without limit.
        v = hv / hv.norm()
        # The estimate no longer changes, so it has converged.
        if abs(new_eigenvalue - eigenvalue) <= tol * abs(new_eigenvalue):
            return new_eigenvalue
        eigenvalue = new_eigenvalue
    return eigenvalue
