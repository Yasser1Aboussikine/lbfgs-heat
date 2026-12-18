"""E03: train the heat-conduction network once with L-BFGS and once with GD, and compare.

Run:  uv run python experiments/e03_main_run.py
"""

import json

# The main demonstration: same data, same starting weights, same budget, two methods.
# E09 repeats the comparison over 10 seeds, because one run alone proves little.
import matplotlib.pyplot as plt
import pandas as pd

from common import FIGURES, RESULTS
from lbfgs_heat import setup_torch
from lbfgs_heat.gd import GDConfig, gradient_descent
from lbfgs_heat.heat import exact_cooling_time, make_splits
from lbfgs_heat.lbfgs import LBFGSConfig, lbfgs
from lbfgs_heat.metrics import centre_cooling_time, errors
from lbfgs_heat.model import MSEObjective, make_mlp

SEED = 0
BUDGET = 20_000  # gradient evaluations per method


def gd_step() -> float:
    """Best fixed GD step from the E02 sweep (run e02_gd_tuning.py first)."""
    best = RESULTS / "e02_best_step.json"
    if not best.exists():
        raise SystemExit("Run experiments/e02_gd_tuning.py first: it picks the GD step used here.")
    return json.loads(best.read_text())["best_step"]


def main():
    """Train with both methods, write the summary table and draw the two curves."""
    setup_torch()
    # Both runs use the same obj and the same theta0, so only the method differs.
    train, val, test, scaler = make_splits(seed=SEED)
    obj = MSEObjective(make_mlp(seed=SEED), train.inputs, train.targets)
    theta0 = obj.initial_point()

    def log_test_error(k, theta):
        """Test error every 25 iterations only, because computing it at each step would slow the run."""
        return {"test_rmse_c": errors(obj, theta, test, scaler)["rmse_c"]} if k % 25 == 0 else {}

    # Dictionaries keep their order: L-BFGS is trained first, then GD with the step from E02.
    runs = {
        "L-BFGS": lbfgs(obj, theta0, LBFGSConfig(max_evals=BUDGET), callback=log_test_error),
        "GD": gradient_descent(obj, theta0, GDConfig(step=gd_step(), max_evals=BUDGET), callback=log_test_error),
    }

    summary = []
    # Save the full curve of each run and one summary line.
    for name, result in runs.items():
        result.frame().to_csv(RESULTS / f"e03_history_{name}.csv", index=False)
        summary.append({
            "method": name, "status": result.status, "n_evals": result.n_evals, "loss": result.f,
            "grad_norm": result.grad_norm, "seconds": result.seconds,
            **errors(obj, result.x, test, scaler),
            "cooling_time_s": centre_cooling_time(obj, result.x, scaler),
        })
    table = pd.DataFrame(summary)
    table.to_csv(RESULTS / "e03_summary.csv", index=False)
    print(table.to_string(index=False))
    # Reference value to compare with the cooling_time_s column printed above.
    print(f"exact cooling time to 30 C: {exact_cooling_time(30.0, scaler.rod):.1f} s")

    fig, (ax_loss, ax_err) = plt.subplots(1, 2, figsize=(10, 4))
    for name, result in runs.items():
        history = result.frame()
        ax_loss.semilogy(history["n_evals"], history["loss"], label=name)
        # Keep the iterations at which the test error was measured.
        logged = history.dropna(subset=["test_rmse_c"])
        ax_err.semilogy(logged["n_evals"], logged["test_rmse_c"], label=name)
    ax_loss.set(xlabel="gradient evaluations", ylabel="training loss (scaled MSE)")
    ax_err.set(xlabel="gradient evaluations", ylabel="test RMSE (°C)")
    for ax in (ax_loss, ax_err):
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "e03_convergence.png", dpi=200)


if __name__ == "__main__":
    main()
