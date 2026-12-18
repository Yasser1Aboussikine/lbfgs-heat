"""E06: convergence and refinement study.

Part A, tolerance ε: one run per seed with a tiny ε. Stopping at a larger ε gives exactly the
    prefix of that run, so the first logged iterate with ‖∇L‖ < ε is what a run with tolerance ε returns.
Part B, observed rate: linear-rate fit of the loss over the final iterations, and the Hessian
    spectrum at the solution (local convexity, condition number, size of the loss gap for a given ε).
Part C, model refinement: training set size N and network width, to see which error source dominates.

Run:  uv run python experiments/e06_convergence.py
      uv run python experiments/e06_convergence.py plot   (redraw the figure from saved CSVs)
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import torch

from common import FIGURES, RESULTS, heat_problem, iqr_summary, run_parallel, train_and_measure
from lbfgs_heat import setup_torch
from lbfgs_heat.curvature import hessian_spectrum_summary

TOLERANCES = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
SEEDS = range(5)
# Part C: is the final error limited by the data, by the size of the network or by the optimiser?
N_TRAIN = [125, 250, 500, 1000, 4000]
WIDTHS = [8, 16, 32]


def tolerance_rows(row: dict) -> list[dict]:
    """From one long run, read what would have been returned for each tolerance ε."""
    history = pd.DataFrame(row["history"])
    out = []
    for eps in TOLERANCES:
        # First iteration at which the gradient is below ε. If there is none, use the last iteration.
        hit = history[history["grad_norm"] < eps]
        reached = len(hit) > 0
        at = hit.iloc[0] if reached else history.iloc[-1]
        out.append({"seed": row["seed"], "eps": eps, "reached": reached, "n_evals": at["n_evals"],
                    "loss": at["loss"], "grad_norm": at["grad_norm"], "test_rmse_c": at["test_rmse_c"]})
    return out


def linear_rate(history: pd.DataFrame) -> dict:
    """Fit log(f_k − f_final) ≈ a + k·log(r) on the middle of the run, before round-off dominates."""
    # Linear convergence means that the gap to the final loss is multiplied by the same r < 1 at each
    # iteration. Then log(gap) is a straight line in k, and its slope is log(r).
    f_final = history["loss"].iloc[-1]
    gap = history["loss"].iloc[:-1] - f_final
    k = history["iter"].iloc[:-1]
    # Leave out the first third (not yet in the final regime) and the gaps so small that they are noise.
    keep = (gap > 1e3 * np.finfo(float).eps * f_final) & (k >= k.max() // 3)
    # Degree 1 = straight line. [0] is its slope.
    slope = np.polyfit(k[keep], np.log(gap[keep]), 1)[0]
    # Second estimate: how much the gradient shrinks from one iteration to the next.
    ratios = (history["grad_norm"].iloc[1:].to_numpy() / history["grad_norm"].iloc[:-1].to_numpy())
    return {"rate_r": float(np.exp(slope)), "median_grad_ratio": float(np.median(ratios[len(ratios) // 3:]))}


def main():
    """Run parts A, B and C one after the other and save every table."""
    setup_torch()
    # Part A + B: tolerance refinement from runs with a tiny ε.
    # ε = 1e-9 is tiny on purpose, so that each run goes as far as it can.
    jobs = [{"method": "lbfgs", "seed": s, "config": {"grad_tol": 1e-9, "max_evals": 50_000}, "keep_history": True} for s in SEEDS]
    runs = run_parallel(train_and_measure, jobs)
    tol_table = pd.DataFrame([r for _, row in runs.iterrows() for r in tolerance_rows(row)])
    tol_table.to_csv(RESULTS / "e06_tolerance.csv", index=False)
    print(tol_table.groupby("eps")[["reached", "n_evals", "loss", "test_rmse_c"]].median().to_string())
    print("final status per seed:", runs["status"].tolist())

    seed0 = runs[runs["seed"] == 0].iloc[0]
    history0 = pd.DataFrame(seed0["history"])
    history0.to_csv(RESULTS / "e06_history_seed0.csv", index=False)
    rate = linear_rate(history0)
    steps = history0.iloc[1:]
    # Numbers quoted in the report: the rate, the angles, and the share of pairs accepted.
    checks = {
        **rate,
        "min_cos_angle": steps["cos_angle"].min(),
        "median_cos_angle": steps["cos_angle"].median(),
        "fraction_pairs_stored": steps["stored"].astype(bool).mean(),
    }

    # Hessian spectrum at the start and at the final iterate of seed 0.
    p = heat_problem(0)
    # Compare the curvature where the training starts with the curvature where it ends.
    solution = torch.tensor(seed0["theta"])
    spectrum_end = hessian_spectrum_summary(p.obj, solution)
    spectrum_start = hessian_spectrum_summary(p.obj, p.theta0)
    checks |= {f"end_{k}": v for k, v in spectrum_end.items()} | {f"start_{k}": v for k, v in spectrum_start.items()}
    # Near a minimiser, f − f* ≈ ‖g‖²/(2λ) with λ between λ_min and λ_max.
    # Worst case: the smallest positive curvature gives the largest possible remaining gap.
    checks["loss_gap_bound_at_eps_1e-6"] = (1e-6) ** 2 / (2 * spectrum_end["lambda_min_positive"])
    pd.Series(checks).to_csv(RESULTS / "e06_convergence_checks.csv", header=["value"])
    print(pd.Series(checks).to_string())

    # Part C: data size and network width.
    # 5 data sizes × 3 widths × 5 seeds = 75 trainings.
    jobs = [
        {"method": "lbfgs", "seed": s, "config": {"max_evals": 20_000}, "problem": {"n_train": n, "widths": (2, w, w, 1)}}
        for n in N_TRAIN for w in WIDTHS for s in SEEDS
    ]
    refine = run_parallel(train_and_measure, jobs)
    # widths is a tuple such as (2, 16, 16, 1). The hidden width is its second element.
    refine["width"] = refine["widths"].map(lambda w: w[1])
    refine.drop(columns="widths").to_csv(RESULTS / "e06_refinement.csv", index=False)
    refine_summary = iqr_summary(refine, ["n_train", "width"], ["rmse_c", "max_err_c", "loss", "n_evals"])
    refine_summary.to_csv(RESULTS / "e06_refinement_summary.csv", index=False)
    print(refine_summary[["n_train", "width", "rmse_c_median", "loss_median", "n_evals_median"]].to_string(index=False))

    plot(tol_table, history0, refine_summary)


def plot(tol_table: pd.DataFrame, history0: pd.DataFrame, refine_summary: pd.DataFrame) -> None:
    """Left: error against ε. Middle: convergence of seed 0. Right: error against the number of points."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]
    med = tol_table.groupby("eps")[["test_rmse_c", "loss", "reached"]].median()
    # Solid points: at least half of the seeds reached this ε. Crosses: they did not.
    reached = med[med["reached"] >= 0.5]
    ax.loglog(reached.index, reached["test_rmse_c"], "o-", label="test RMSE (°C)")
    # 60·√loss converts the scaled loss into an error in °C.
    ax.loglog(reached.index, np.sqrt(reached["loss"]) * 60, "s--", label="train RMSE (°C)")
    missed = med[med["reached"] < 0.5]
    if len(missed):
        ax.loglog(missed.index, missed["test_rmse_c"], "x", color="C0", ms=9,
                  label="ε not reached in 10 000 iterations\n(value at the last iterate)")
    # Stricter tolerances on the right.
    ax.invert_xaxis()
    ax.set(xlabel="gradient tolerance ε", ylabel="error (°C), median of 5 seeds")
    ax.legend(fontsize=8)

    ax = axes[1]
    # 1e-18 avoids the logarithm of zero at the last point.
    ax.semilogy(history0["iter"], history0["loss"] - history0["loss"].iloc[-1] + 1e-18, label="f_k − f_final")
    ax.semilogy(history0["iter"], history0["grad_norm"], label="‖∇L‖")
    ax.set(xlabel="iteration (seed 0)", ylabel="value")
    ax.legend()

    ax = axes[2]
    for width, group in refine_summary.groupby("width"):
        ax.loglog(group["n_train"], group["rmse_c_median"], "o-", label=f"width {width}")
    ax.set(xlabel="training points N", ylabel="test RMSE (°C), median")
    ax.set_xticks(N_TRAIN, [str(n) for n in N_TRAIN])
    ax.set_yticks([0.01, 0.02, 0.03, 0.05], ["0.01", "0.02", "0.03", "0.05"])
    ax.minorticks_off()
    ax.legend()

    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "e06_convergence.png", dpi=200)
    plt.close(fig)


def plot_from_csv() -> None:
    """Redraw the figure from the saved tables, without training again."""
    plot(pd.read_csv(RESULTS / "e06_tolerance.csv"), pd.read_csv(RESULTS / "e06_history_seed0.csv"),
         pd.read_csv(RESULTS / "e06_refinement_summary.csv"))


if __name__ == "__main__":
    if sys.argv[1:] == ["plot"]:
        plot_from_csv()
    else:
        main()
