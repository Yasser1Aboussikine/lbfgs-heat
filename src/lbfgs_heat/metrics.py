"""Accuracy and physics checks for a trained network, all reported in physical units."""

import math

import torch

from .heat import Dataset, Scaler
from .model import MSEObjective


def predicted_temperature(obj: MSEObjective, theta: torch.Tensor, data: Dataset, scaler: Scaler) -> torch.Tensor:
    """Network prediction in °C at the points of a data set."""
    return scaler.temperature(obj.predict(theta, data.inputs))


def errors(obj: MSEObjective, theta: torch.Tensor, data: Dataset, scaler: Scaler) -> dict:
    """RMSE and max error (°C) against the noise-free exact temperature."""
    # Error at each point, always against the exact temperature, even when the training data were noisy.
    err = predicted_temperature(obj, theta, data, scaler) - data.true_temp
    return {
        # typical error: square, average, square root
        "rmse_c": err.pow(2).mean().sqrt().item(),
        # worst point
        "max_err_c": err.abs().max().item(),
        # size of the error compared with the size of the solution (no unit)
        "rel_l2": (err.norm() / data.true_temp.norm()).item(),
    }


def centre_cooling_time(obj: MSEObjective, theta: torch.Tensor, scaler: Scaler, target_temp: float = 30.0, tol: float = 1e-6) -> float:
    """Time (s) for the predicted centre temperature T̂(L/2, t) to fall to target_temp, by bisection.

    Returns NaN if the prediction does not cross target_temp inside [0, t_end].
    """
    # This is the engineering question of the project: when does the centre reach 30 °C?
    # There is no formula for the network's answer, so we solve T̂(L/2, t) = 30 numerically.
    rod = scaler.rod

    def gap(t: float) -> float:
        """Predicted centre temperature minus the target. Its zero is the time that we look for."""
        inputs = scaler.inputs(torch.tensor([rod.length / 2]), torch.tensor([t])).to(obj.inputs.dtype)
        return scaler.temperature(obj.predict(theta, inputs)).item() - target_temp

    # Bisection: the gap is positive at lo (too hot) and negative at hi (already colder).
    lo, hi = 0.0, rod.t_end
    # Same sign at both ends: the curve does not cross the target, so there is no answer.
    if gap(lo) * gap(hi) > 0:
        return math.nan
    # Each pass halves the interval: about 30 passes to go from 600 s to one millionth of a second.
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        # The sign changes between lo and mid, so the zero is in the first half. Otherwise in the second.
        if gap(lo) * gap(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def pde_residual(obj: MSEObjective, theta: torch.Tensor, data: Dataset, scaler: Scaler) -> torch.Tensor:
    """r = ∂T̂/∂t − D·∂²T̂/∂x² (°C/s) at the data points.

    The network never saw the PDE during training, so this is an independent physics check.
    """
    # Here we differentiate the network with respect to its INPUTS x and t, not its weights.
    obj.load(theta)
    # requires_grad_ asks PyTorch to record what is done with x and t.
    x = data.x.clone().requires_grad_(True)
    t = data.t.clone().requires_grad_(True)
    # Predicted temperature in °C as a function of the physical x and t, so the derivatives come out in
    # physical units (°C/s and °C/m²).
    temp = scaler.temperature(obj.model(scaler.inputs(x, t).to(obj.inputs.dtype)))
    # Each prediction depends only on its own point, so the gradient of the sum gives all the pointwise
    # derivatives in one call. create_graph=True lets us differentiate dT_dx once more.
    dT_dx, dT_dt = torch.autograd.grad(temp.sum(), (x, t), create_graph=True)
    d2T_dx2 = torch.autograd.grad(dT_dx.sum(), x)[0]
    # Zero everywhere for the exact solution. The size of r tells how well the heat equation is obeyed.
    return (dT_dt - scaler.rod.diffusivity * d2T_dx2).detach()
