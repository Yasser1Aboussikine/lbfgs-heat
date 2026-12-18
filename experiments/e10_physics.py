"""E10: physical interpretation and validation of the trained surrogates.

For L-BFGS and GD (best α) over 10 seeds:
  - cooling time of the rod centre to 30 °C vs the exact 453.9 s
  - boundary (T = 20 °C at both ends) and initial-condition errors; these are learned from data, not enforced
  - PDE residual ∂T̂/∂t − D ∂²T̂/∂x², compared with the size of ∂T/∂t itself
  - decay rate of the centre temperature vs the exact D·π²/L²
  - symmetry T̂(x, t) = T̂(L − x, t)
  - extrapolation beyond the training window (t up to 2·t_end), a limitation of a data-driven surrogate

Run:  uv run python experiments/e10_physics.py
"""


import matplotlib.pyplot as plt
import numpy as np
import torch

from common import FIGURES, RESULTS, gd_best_step, heat_problem, iqr_summary, run_parallel
from lbfgs_heat import setup_torch
from lbfgs_heat.gd import GDConfig, gradient_descent
from lbfgs_heat.heat import exact_cooling_time, exact_temperature, grid_points
from lbfgs_heat.lbfgs import LBFGSConfig, lbfgs
from lbfgs_heat.metrics import centre_cooling_time, errors, pde_residual

# A small loss does not prove that the physics is right, so these checks look at the trained network as
# an engineer would. None of these quantities was used during the training.
SEEDS = range(10)
BUDGET = 20_000


def train(method: str, seed: int):
    """Train one network and return (problem, final weights)."""
    p = heat_problem(seed)
    if method == "L-BFGS":
        result = lbfgs(p.obj, p.theta0, LBFGSConfig(max_evals=BUDGET))
    else:
        result = gradient_descent(p.obj, p.theta0, GDConfig(step=gd_best_step(), max_evals=BUDGET))
    return p, result.x


def predict(p, theta: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Temperature in °C at any positions x (m) and times t (s)."""
    return p.scaler.temperature(p.obj.predict(theta, p.scaler.inputs(x, t)))


def physics_checks(method: str, seed: int) -> dict:
    p, theta = train(method, seed)
    rod = p.scaler.rod
    # One point per second in time and one per millimetre along the rod.
    t = torch.linspace(0, rod.t_end, 601)
    x = torch.linspace(0, rod.length, 501)
    zeros_t, zeros_x = torch.zeros_like(t), torch.zeros_like(x)

    # Boundary and initial conditions.
    # T̂ at x = 0 and at x = L for all times, then T̂ at t = 0 for all positions.
    left = predict(p, theta, zeros_t, t)
    right = predict(p, theta, torch.full_like(t, rod.length), t)
    initial = predict(p, theta, x, zeros_x)

    # PDE residual on the test grid, relative to the typical size of ∂T/∂t.
    residual = pde_residual(p.obj, theta, p.test, p.scaler)
    # Derivative of the exact formula: the excess temperature decays at the rate D·π²/L².
    exact_dTdt = -rod.decay_rate * (p.test.true_temp - rod.boundary_temp)

    # Decay rate from a log-linear fit of the centre temperature excess.
    # The excess above 20 °C is A·exp(-rate·t), so its logarithm is a straight line of slope -rate.
    # clamp_min avoids the logarithm of a negative number if the network goes below 20 °C.
    centre_excess = predict(p, theta, torch.full_like(t, rod.length / 2), t) - rod.boundary_temp
    fitted_rate = -np.polyfit(t.numpy(), np.log(centre_excess.clamp_min(1e-6).numpy()), 1)[0]

    # Symmetry about the centre, on the test grid.
    # The exact temperature is symmetric about the middle of the rod. Nobody told the network.
    mirrored = predict(p, theta, rod.length - p.test.x, p.test.t)
    symmetric_gap = (predict(p, theta, p.test.x, p.test.t) - mirrored).abs().max().item()

    # Extrapolation: times beyond the training window.
    # The network was trained on 0-600 s. Here we ask for 600-1200 s, where nothing guides it.
    t_far = torch.linspace(rod.t_end, 2 * rod.t_end, 121)
    xx, tt = torch.meshgrid(torch.linspace(0, rod.length, 51), t_far, indexing="ij")
    extrap_err = (predict(p, theta, xx.reshape(-1), tt.reshape(-1)) - exact_temperature(xx.reshape(-1), tt.reshape(-1), rod)).abs()

    cooling = centre_cooling_time(p.obj, theta, p.scaler)
    return {
        "method": method, "seed": seed, **errors(p.obj, theta, p.test, p.scaler),
        "cooling_time_s": cooling, "cooling_time_error_s": cooling - exact_cooling_time(30.0, rod),
        # largest error at the two ends, which should stay at 20 °C
        "bc_max_err_c": max((left - 20).abs().max().item(), (right - 20).abs().max().item()),
        "ic_max_err_c": (initial - exact_temperature(x, zeros_x, rod)).abs().max().item(),
        "pde_residual_rms": residual.pow(2).mean().sqrt().item(),
        "dTdt_rms": exact_dTdt.pow(2).mean().sqrt().item(),
        # 0 = the heat equation is obeyed exactly
        "pde_residual_relative": (residual.pow(2).mean().sqrt() / exact_dTdt.pow(2).mean().sqrt()).item(),
        "decay_rate_fit": fitted_rate, "decay_rate_exact": rod.decay_rate,
        "decay_rate_rel_err": fitted_rate / rod.decay_rate - 1,
        "symmetry_max_gap_c": symmetric_gap,
        "extrapolation_max_err_c": extrap_err.max().item(),
    }


def main():
    """Run the checks for both methods and 10 seeds, then save the tables and draw the figure."""
    setup_torch()
    table = run_parallel(physics_checks, [{"method": m, "seed": s} for m in ("L-BFGS", "GD") for s in SEEDS])
    table.to_csv(RESULTS / "e10_physics.csv", index=False)
    columns = [c for c in table.columns if c not in ("method", "seed", "decay_rate_exact")]
    summary = iqr_summary(table, "method", columns)
    summary.to_csv(RESULTS / "e10_physics_summary.csv", index=False)
    print(summary[["method"] + [c for c in summary.columns if c.endswith("_median")]].T.to_string())
    print(f"exact cooling time: {exact_cooling_time(30.0, heat_problem(0).scaler.rod):.2f} s")
    plot()


def plot() -> None:
    """Profiles, centre temperature, and one error map per method (seed 0)."""
    models = {method: train(method, 0) for method in ("L-BFGS", "GD")}
    p = models["L-BFGS"][0]
    rod = p.scaler.rod
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # Profiles at several times.
    ax = axes[0, 0]
    x = torch.linspace(0, rod.length, 201)
    # One colour per time: solid = exact, dashed = L-BFGS, dotted = GD.
    for i, time_s in enumerate([0, 100, 300, 600]):
        t = torch.full_like(x, float(time_s))
        ax.plot(x * 100, exact_temperature(x, t, rod), "k-", lw=1, label="exact" if i == 0 else None)
        for (method, (pm, theta)), style in zip(models.items(), ["--", ":"]):
            ax.plot(x * 100, predict(pm, theta, x, t), style, color=f"C{i}", label=f"{method}" if i == 0 else None)
        ax.annotate(f"t = {time_s} s", (25, exact_temperature(torch.tensor(0.25), torch.tensor(float(time_s)), rod)), fontsize=8)
    ax.set(xlabel="x (cm)", ylabel="T (°C)", title="Temperature profiles")
    ax.legend(fontsize=8)

    # Centre temperature in time, including extrapolation.
    ax = axes[0, 1]
    t = torch.linspace(0, 2 * rod.t_end, 401)
    centre = torch.full_like(t, rod.length / 2)
    ax.plot(t, exact_temperature(centre, t, rod), "k-", label="exact")
    for method, (pm, theta) in models.items():
        ax.plot(t, predict(pm, theta, centre, t), "--", label=method)
    # Right of this line the network extrapolates.
    ax.axvline(rod.t_end, color="gray", ls=":", label="end of training window")
    ax.axhline(30, color="gray", lw=0.6)
    ax.axvline(exact_cooling_time(30.0, rod), color="C3", lw=0.6)
    ax.set(xlabel="t (s)", ylabel="T(L/2, t) (°C)", title="Centre temperature")
    ax.legend(fontsize=8)

    # Error maps.
    grid = grid_points(p.scaler)
    shape = (101, 61)
    # The grid is a flat list of points: reshape puts it back as 101 positions × 61 times.
    for ax, (method, (pm, theta)) in zip(axes[1], models.items()):
        err = (predict(pm, theta, grid.x, grid.t) - grid.true_temp).abs().reshape(shape)
        image = ax.pcolormesh(grid.t.reshape(shape), grid.x.reshape(shape) * 100, err, shading="auto", cmap="viridis")
        fig.colorbar(image, ax=ax, label="|T̂ − T| (°C)")
        ax.set(xlabel="t (s)", ylabel="x (cm)", title=f"{method}: absolute error, max {err.max():.2f} °C")

    fig.tight_layout()
    fig.savefig(FIGURES / "e10_physics.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
