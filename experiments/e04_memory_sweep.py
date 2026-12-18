"""E04: effect of the L-BFGS memory m (number of stored (s, y) pairs).

Larger m means a better curvature model but 2·m·n stored numbers and O(m·n) work per iteration.

Run:  uv run python experiments/e04_memory_sweep.py
"""

from common import RESULTS, iqr_summary, run_parallel, train_and_measure
from plots import parameter_sweep_figure

# m = 1 keeps almost no memory. m = 10 is the value used in all the other experiments.
MEMORIES = [1, 3, 5, 10, 20]
SEEDS = range(10)
BUDGET = 20_000
# Number of weights, used to compute the size of the memory.
N_PARAMS = 337


def main():
    """Train for each m and each seed, then summarise with medians and draw the figure."""
    # 5 memories × 10 seeds = 50 trainings. Only the curves of seed 0 are kept, for the plot.
    jobs = [
        {"method": "lbfgs", "seed": seed, "config": {"memory": m, "max_evals": BUDGET}, "keep_history": seed == 0}
        for m in MEMORIES for seed in SEEDS
    ]
    table = run_parallel(train_and_measure, jobs)
    # m pairs, two vectors per pair (s and y), 337 numbers per vector.
    table["stored_floats"] = 2 * table["memory"] * N_PARAMS
    table.drop(columns="history").to_csv(RESULTS / "e04_memory.csv", index=False)

    # Cost to reach two accuracy levels, final accuracy, cost per iteration and safety checks.
    columns = ["evals_to_loss_1e-05", "evals_to_rmse_0.1C", "n_evals", "rmse_c", "max_err_c",
               "ls_evals_per_iter", "ms_per_eval", "skipped_updates", "min_cos_angle"]
    summary = iqr_summary(table, "memory", columns)
    summary.to_csv(RESULTS / "e04_memory_summary.csv", index=False)
    print(summary[["memory"] + [c for c in summary.columns if c.endswith("_median")]].to_string(index=False))
    parameter_sweep_figure(table, "memory", "memory m", "e04_memory")


if __name__ == "__main__":
    main()
