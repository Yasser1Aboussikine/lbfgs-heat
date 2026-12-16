"""Accuracy and physics checks for a trained network, all reported in physical units."""

import math

import torch

from .heat import Dataset, Scaler
from .model import MSEObjective


def predicted_temperature(obj: MSEObjective, theta: torch.Tensor, data: Dataset, scaler: Scaler) -> torch.Tensor:
    return scaler.temperature(obj.predict(theta, data.inputs))


def errors(obj: MSEObjective, theta: torch.Tensor, data: Dataset, scaler: Scaler) -> dict:
    """RMSE and max error (°C) against the noise-free exact temperature."""
    err = predicted_temperature(obj, theta, data, scaler) - data.true_temp
    return {
        "rmse_c": err.pow(2).mean().sqrt().item(),
        "max_err_c": err.abs().max().item(),
        "rel_l2": (err.norm() / data.true_temp.norm()).item(),
    }


def centre_cooling_time(obj: MSEObjective, theta: torch.Tensor, scaler: Scaler, target_temp: float = 30.0, tol: float = 1e-6) -> float:
    """Time (s) for the predicted centre temperature T̂(L/2, t) to fall to target_temp, by bisection.

    Returns NaN if the prediction does not cross target_temp inside [0, t_end].
    """
    rod = scaler.rod

    def gap(t: float) -> float:
        inputs = scaler.inputs(torch.tensor([rod.length / 2]), torch.tensor([t])).to(obj.inputs.dtype)
        return scaler.temperature(obj.predict(theta, inputs)).item() - target_temp

    lo, hi = 0.0, rod.t_end
    if gap(lo) * gap(hi) > 0:
        return math.nan
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if gap(lo) * gap(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def pde_residual(obj: MSEObjective, theta: torch.Tensor, data: Dataset, scaler: Scaler) -> torch.Tensor:
    """r = ∂T̂/∂t − D·∂²T̂/∂x² (°C/s) at the data points.

    The network never saw the PDE during training, so this is an independent physics check.
    """
    obj.load(theta)
    x = data.x.clone().requires_grad_(True)
    t = data.t.clone().requires_grad_(True)
    temp = scaler.temperature(obj.model(scaler.inputs(x, t).to(obj.inputs.dtype)))
    dT_dx, dT_dt = torch.autograd.grad(temp.sum(), (x, t), create_graph=True)
    d2T_dx2 = torch.autograd.grad(dT_dx.sum(), x)[0]
    return (dT_dt - scaler.rod.diffusivity * d2T_dx2).detach()
