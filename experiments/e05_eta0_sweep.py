"""E05: effect of the initial line-search step η0.

With the γ = sᵀy/yᵀy scaling, η = 1 is the "natural" quasi-Newton step. Other values cost extra
line-search evaluations (backtracking for η0 > 1, expansion for η0 < 1).

Run:  uv run python experiments/e05_eta0_sweep.py
"""

from common import RESULTS, iqr_summary, run_parallel, train_and_measure
from plots import parameter_sweep_figure

# Too short, natural, too long.
ETA0 = [0.25, 1.0, 4.0]
SEEDS = range(10)
BUDGET = 20_000


def main():
    """Train for each η0 and each seed, then summarise with medians and draw the figure."""
    # 3 values × 10 seeds = 30 trainings.
    jobs = [
        {"method": "lbfgs", "seed": seed, "config": {"initial_step": eta, "max_evals": BUDGET}, "keep_history": seed == 0}
        for eta in ETA0 for seed in SEEDS
    ]
    table = run_parallel(train_and_measure, jobs)
    table.drop(columns="history").to_csv(RESULTS / "e05_eta0.csv", index=False)

    # ls_evals_per_iter shows directly how much work the line search wastes when η0 is badly chosen.
    columns = ["evals_to_loss_1e-05", "n_iter", "n_evals", "rmse_c", "ls_evals_per_iter", "restarts"]
    summary = iqr_summary(table, "initial_step", columns)
    summary.to_csv(RESULTS / "e05_eta0_summary.csv", index=False)
    print(summary[["initial_step"] + [c for c in summary.columns if c.endswith("_median")]].to_string(index=False))
    parameter_sweep_figure(table, "initial_step", "η0", "e05_eta0")


if __name__ == "__main__":
    main()
