"""E07: stability and sensitivity.

A. Seeds: 20 random initialisations for GD (best α from E02) and L-BFGS. Spread of results, poor minima.
B. Data noise: Gaussian noise of σ °C on the training temperatures. Our L-BFGS and SciPy's L-BFGS-B
   (an independent implementation) are both run to convergence. If they agree for every σ, the error
   growth comes from the least-squares problem itself (model sensitivity), not from our algorithm.
C. Tiny perturbations of the initial weights: do the final weights and predictions change?
D. Precision: float32 vs float64, run with a tolerance that cannot be met, to see where each stops.

Run:  uv run python experiments/e07_stability.py              (all sections)
      uv run python experiments/e07_stability.py precision    (only some sections; the figure uses saved CSVs)
      uv run python experiments/e07_stability.py plot         (redraw the figure only)
"""

import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize
import torch

from common import (FIGURES, RESULTS, gd_best_step, heat_problem, iqr_summary, run_parallel, status_counts,
                    train_and_measure)
from lbfgs_heat.lbfgs import LBFGSConfig, lbfgs
from lbfgs_heat.metrics import errors

# Each section below answers one question of the form "does the result change if ... changes?".
SEEDS = range(20)
NOISE = [0.0, 0.1, 0.5, 1.0, 2.0]  # °C
NOISE_SEEDS = range(5)
PERTURBATIONS = [0.0, 1e-12, 1e-8, 1e-4]  # relative size of the change to θ0
BUDGET = 20_000
POOR_RMSE = 1.0  # °C, a run above this is counted as a poor result


def scipy_lbfgs(seed: int, noise_std: float) -> dict:
    """Reference: SciPy L-BFGS-B (Fortran code by Byrd, Lu, Nocedal, Zhu) with the same memory."""
    p = heat_problem(seed, noise_std=noise_std)

    def fun(theta: np.ndarray):
        """SciPy works with NumPy arrays and our loss with tensors: convert on the way in and on the way out."""
        f, g = p.obj(torch.from_numpy(theta))
        return f, g.numpy()

    # maxcor = memory m, gtol = gradient tolerance (on the largest component), ftol = loss tolerance.
    res = scipy.optimize.minimize(fun, p.theta0.numpy(), jac=True, method="L-BFGS-B",
                                  options={"maxcor": 10, "gtol": 1e-6, "ftol": 1e-15, "maxfun": BUDGET, "maxiter": BUDGET})
    theta = torch.from_numpy(res.x)
    return {"method": "scipy L-BFGS-B", "seed": seed, "noise_std": noise_std, "n_evals": res.nfev,
            "loss": res.fun, **errors(p.obj, theta, p.test, p.scaler)}


def perturbed_start(delta: float) -> dict:
    """Train seed 0 after moving the starting weights by a relative distance `delta`."""
    p = heat_problem(0)
    # Random direction, always the same one (fixed seed), scaled to the length delta·‖θ0‖.
    noise = torch.randn(p.theta0.numel(), generator=torch.Generator().manual_seed(123))
    theta0 = p.theta0 + delta * p.theta0.norm() * noise / noise.norm()
    result = lbfgs(p.obj, theta0, LBFGSConfig(max_evals=BUDGET))
    prediction = p.obj.predict(result.x, p.test.inputs).squeeze(1)
    return {"delta": delta, "status": result.status, "n_evals": result.n_evals, "loss": result.f,
            **errors(p.obj, result.x, p.test, p.scaler), "theta": result.x.tolist(), "prediction": prediction.tolist()}


def seeds_section(alpha: float) -> None:
    """A: 20 seeds for each method. Is the result always good, or only for lucky starting weights?"""
    # GD takes many more iterations, so its test error is logged only every 10 iterations.
    jobs = [{"method": "gd", "seed": s, "config": {"step": alpha, "max_evals": BUDGET}, "log_every": 10} for s in SEEDS]
    jobs += [{"method": "lbfgs", "seed": s, "config": {"max_evals": BUDGET}} for s in SEEDS]
    seeds = run_parallel(train_and_measure, jobs)
    seeds.to_csv(RESULTS / "e07_seeds.csv", index=False)
    summary = iqr_summary(seeds, "method", ["rmse_c", "max_err_c", "loss", "n_evals", "seconds"])
    # Number of seeds whose final error is above 1 °C.
    summary["poor_runs"] = summary["method"].map(seeds.groupby("method")["rmse_c"].agg(lambda r: int((r > POOR_RMSE).sum())))
    summary.to_csv(RESULTS / "e07_seeds_summary.csv", index=False)
    print(summary.to_string(index=False))


def noise_section(alpha: float) -> None:
    """B: noisy measurements. Is the error growth caused by our code or by the noise itself?"""
    jobs = [{"method": "lbfgs", "seed": s, "config": {"max_evals": BUDGET}, "problem": {"noise_std": sigma}}
            for sigma in NOISE for s in NOISE_SEEDS]
    jobs += [{"method": "gd", "seed": s, "config": {"step": alpha, "max_evals": BUDGET}, "problem": {"noise_std": sigma}, "log_every": 10}
             for sigma in NOISE for s in NOISE_SEEDS]
    noise = run_parallel(train_and_measure, jobs)
    # Same seeds and same noise for SciPy, which uses the same method but not our code.
    noise = pd.concat([noise, run_parallel(scipy_lbfgs, [{"seed": s, "noise_std": sigma} for sigma in NOISE for s in NOISE_SEEDS])])
    noise.to_csv(RESULTS / "e07_noise.csv", index=False)
    summary = iqr_summary(noise, ["method", "noise_std"], ["rmse_c", "max_err_c", "loss"])
    summary.to_csv(RESULTS / "e07_noise_summary.csv", index=False)
    print(summary[["method", "noise_std", "rmse_c_median", "loss_median"]].to_string(index=False))


def perturbation_section(alpha: float) -> None:
    """C: a tiny change of the starting weights. The final weights end up 10 to 20 % apart, but the
    temperatures differ by less than 0.1 °C: several sets of weights describe the same physics.
    """
    perturb = run_parallel(perturbed_start, [{"delta": d} for d in PERTURBATIONS])
    # The run without any perturbation, to which the others are compared.
    reference = perturb[perturb["delta"] == 0].iloc[0]
    # How far the final WEIGHTS moved (relative distance).
    perturb["theta_change"] = perturb["theta"].map(
        lambda t: float(np.linalg.norm(np.subtract(t, reference["theta"])) / np.linalg.norm(reference["theta"])))
    # How far the final TEMPERATURES moved. 60 converts the scaled output into °C.
    perturb["prediction_change_c"] = perturb["prediction"].map(
        lambda pr: 60 * float(np.max(np.abs(np.subtract(pr, reference["prediction"])))))
    perturb = perturb.drop(columns=["theta", "prediction"])
    perturb.to_csv(RESULTS / "e07_perturbation.csv", index=False)
    print(perturb.to_string(index=False))


def precision_section(alpha: float) -> None:
    """D: float32 against float64, with a tolerance that cannot be reached, to see where each stops."""
    jobs = [{"method": "lbfgs", "seed": s, "config": {"grad_tol": 1e-12, "max_evals": 50_000}, "problem": {"dtype": dtype}}
            for dtype in (torch.float32, torch.float64) for s in range(10)]
    precision = run_parallel(train_and_measure, jobs)
    precision["dtype"] = precision["dtype"].map(str)
    precision.to_csv(RESULTS / "e07_precision.csv", index=False)
    summary = iqr_summary(precision, "dtype", ["grad_norm", "loss", "rmse_c", "n_evals"])
    summary["statuses"] = summary["dtype"].map(status_counts(precision, "dtype"))
    summary.to_csv(RESULTS / "e07_precision_summary.csv", index=False)
    print(summary.to_string(index=False))


# Name typed on the command line -> function to run.
SECTIONS = {"seeds": seeds_section, "noise": noise_section, "perturbation": perturbation_section, "precision": precision_section}


def main(sections: list[str]) -> None:
    """Run the named sections (all by default). Each saves its CSV; the figure is drawn from the CSVs."""
    # Every section receives α, even those that do not use it, so that they are all called the same way.
    alpha = gd_best_step()
    for name in sections or SECTIONS:
        SECTIONS[name](alpha)
    plot(*(pd.read_csv(RESULTS / f"e07_{name}.csv") for name in ("seeds", "noise", "precision")))


def plot(seeds: pd.DataFrame, noise: pd.DataFrame, precision: pd.DataFrame) -> None:
    """Left: spread over the seeds. Middle: error against noise. Right: float32 against float64."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]
    # Box = middle half of the 20 seeds, line = median.
    ax.boxplot([seeds.loc[seeds["method"] == m, "rmse_c"] for m in ("gd", "lbfgs")], tick_labels=["GD", "L-BFGS"])
    ax.set_yscale("log")
    ax.set(ylabel=f"test RMSE (°C), {len(SEEDS)} seeds, {BUDGET} evaluations")

    ax = axes[1]
    labels = {"gd": "GD (best α, fixed budget)", "lbfgs": "L-BFGS (ours)", "scipy L-BFGS-B": "SciPy L-BFGS-B"}
    for method, group in noise.groupby("method"):
        med = group.groupby("noise_std")["rmse_c"].median()
        ax.plot(med.index, med.values, "o-", label=labels.get(method, method))
    sigmas = np.array(NOISE)
    # Rule of thumb for least squares: p = 337 free parameters fitted to N = 1000 noisy points keep about
    # σ·√(p/N) of the noise. A curve below it means that the network filters the noise better than this rule.
    ax.plot(sigmas, sigmas * math.sqrt(337 / 1000), "k:", label="σ·√(p/N) (noise fitted by p parameters)")
    ax.set(xlabel="noise σ on training data (°C)", ylabel="test RMSE vs exact (°C), median")
    ax.legend(fontsize=8)

    ax = axes[2]
    # One dot per seed. The legend says why the runs stopped.
    for dtype, group in precision.groupby("dtype"):
        label = dtype.replace("torch.", "")
        statuses = ", ".join(sorted(group["status"].unique()))
        ax.loglog(group["n_evals"], group["rmse_c"], "o", label=f"{label} (stopped: {statuses})")
    ax.set(xlabel="gradient evaluations until the run stopped (ε = 1e-12)", ylabel="final test RMSE (°C)")
    ax.legend(fontsize=8)

    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "e07_stability.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["plot"]:
        plot(*(pd.read_csv(RESULTS / f"e07_{name}.csv") for name in ("seeds", "noise", "precision")))
    else:
        main(sys.argv[1:])
