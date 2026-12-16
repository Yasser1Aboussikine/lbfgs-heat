"""E02: learning-rate sweep for the gradient-descent baseline.

Picks the best fixed step α (so the GD baseline is fair), finds where GD stops converging, and
compares that with the stability limit α < 2/λ_max(∇²L). λ_max is measured both at the initial
weights and at the end of every run.

Run:  uv run python experiments/e02_gd_tuning.py      (about 10 minutes)
Writes results/e02_gd_sweep.csv, results/e02_best_step.json, figures/e02_gd_sweep.png
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES, RESULTS
from lbfgs_heat import setup_torch
from lbfgs_heat.curvature import largest_hessian_eigenvalue
from lbfgs_heat.gd import GDConfig, gradient_descent
from lbfgs_heat.heat import make_splits
from lbfgs_heat.metrics import errors
from lbfgs_heat.model import MSEObjective, make_mlp

STEPS = [0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
SEEDS = range(5)
BUDGET = 20_000
CHECKPOINTS = [500, 2_000, 20_000]  # loss after this many gradient evaluations, reused in E09


def loss_at(history: pd.DataFrame, n_evals: int) -> float:
    reached = history[history["n_evals"] <= n_evals]
    return reached["loss"].iloc[-1]


def run_one(step: float, seed: int) -> dict:
    train, val, test, scaler = make_splits(seed=seed)
    model = make_mlp(seed=seed)
    obj = MSEObjective(model, train.inputs, train.targets)
    val_obj = MSEObjective(model, val.inputs, val.targets)
    theta0 = obj.initial_point()

    result = gradient_descent(obj, theta0, GDConfig(step=step, max_evals=BUDGET))
    history = result.frame()
    diverged = result.status == "diverged" or not np.isfinite(result.f)
    row = {
        "step": step, "seed": seed, "status": result.status, "diverged": diverged,
        "train_loss": result.f, "seconds": result.seconds,
        **{f"loss_at_{c}": loss_at(history, c) for c in CHECKPOINTS},
    }
    if not diverged:
        row |= {
            "val_loss": val_obj(result.x)[0],
            **errors(obj, result.x, test, scaler),
            "lambda_max_final": largest_hessian_eigenvalue(obj, result.x),
        }
    return row


def best_step(table: pd.DataFrame) -> float:
    """Step with the lowest median validation loss among steps where no seed diverged."""
    stable = table.groupby("step").filter(lambda g: not g["diverged"].any())
    return float(stable.groupby("step")["val_loss"].median().idxmin())


def plot(table: pd.DataFrame, alpha_limit: float, chosen: float) -> None:
    stats = table.groupby("step").agg(
        median=("val_loss", "median"), low=("val_loss", "min"), high=("val_loss", "max"),
        lam=("lambda_max_final", "median"), n_diverged=("diverged", "sum"),
    ).reset_index()

    fig, (ax_loss, ax_lam) = plt.subplots(1, 2, figsize=(10, 4))
    ax_loss.loglog(stats["step"], stats["median"], "o-", label="median over seeds")
    ax_loss.fill_between(stats["step"], stats["low"], stats["high"], alpha=0.25, label="min to max")
    for _, row in stats[stats["n_diverged"] > 0].iterrows():
        ax_loss.annotate(f"{int(row['n_diverged'])} diverged", (row["step"], ax_loss.get_ylim()[1]),
                         rotation=90, va="top", ha="center", fontsize=8)
    ax_loss.axvline(alpha_limit, color="k", ls=":", label="2/λ_max at θ0")
    ax_loss.axvline(chosen, color="C3", ls="--", label=f"chosen α = {chosen:g}")
    ax_loss.set(xlabel="GD step α", ylabel=f"validation loss after {BUDGET} evaluations")
    ax_loss.legend(fontsize=8)

    ax_lam.loglog(stats["step"], stats["lam"], "o-", label="λ_max at the end of GD")
    ax_lam.loglog(stats["step"], 2 / stats["step"], "k:", label="2/α (stability edge)")
    ax_lam.set(xlabel="GD step α", ylabel="largest Hessian eigenvalue")
    ax_lam.legend(fontsize=8)
    for ax in (ax_loss, ax_lam):
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "e02_gd_sweep.png", dpi=200)


def main():
    setup_torch()
    train, *_ = make_splits(seed=0)
    obj0 = MSEObjective(make_mlp(seed=0), train.inputs, train.targets)
    lambda0 = largest_hessian_eigenvalue(obj0, obj0.initial_point())
    alpha_limit = 2 / lambda0
    print(f"lambda_max at initial weights (seed 0): {lambda0:.3f}  ->  2/lambda_max = {alpha_limit:.3f}")

    rows = []
    for step in STEPS:
        for seed in SEEDS:
            rows.append(run_one(step, seed))
            r = rows[-1]
            print(f"alpha={step:<5g} seed={seed} {r['status']:<10} train={r['train_loss']:.3e} "
                  f"rmse={r.get('rmse_c', float('nan')):.3f}C lambda_end={r.get('lambda_max_final', float('nan')):.2f}")

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "e02_gd_sweep.csv", index=False)
    chosen = best_step(table)
    summary = {"best_step": chosen, "lambda_max_initial": lambda0, "alpha_limit_initial": alpha_limit}
    (RESULTS / "e02_best_step.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    plot(table, alpha_limit, chosen)


if __name__ == "__main__":
    main()
