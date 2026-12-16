"""E09: comparative evaluation at equal accuracy and at equal budget.

Ours:        GD (best fixed α from E02), GD + Armijo, L-BFGS.
References:  SciPy L-BFGS-B and torch.optim.LBFGS (independent L-BFGS codes, to cross-check ours),
             Adam (what is commonly used to train networks).
The references see the same objective through a wrapper that logs every gradient evaluation.

Run:  uv run python experiments/e09_comparison.py
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize
import torch

from common import (FIGURES, RESULTS, gd_best_step, heat_problem, history_metrics, iqr_summary,
                    run_parallel, train_and_measure)
from lbfgs_heat.metrics import errors

SEEDS = range(10)
BUDGET = 20_000
LABELS = {"gd": "GD (best α)", "gd_armijo": "GD + Armijo", "lbfgs": "L-BFGS (ours)"}


class LoggedObjective:
    """Wraps the training loss so every evaluation is counted and logged with the test RMSE."""

    def __init__(self, p, log_test: bool = True):
        self.p = p
        self.log_test = log_test
        self.rows = []

    def __call__(self, theta: torch.Tensor) -> tuple[float, torch.Tensor]:
        f, g = self.p.obj(theta)
        row = {"n_evals": len(self.rows) + 1, "loss": f}
        if self.log_test:
            row["test_rmse_c"] = errors(self.p.obj, theta, self.p.test, self.p.scaler)["rmse_c"]
        self.rows.append(row)
        return f, g


def reference_run(method: str, seed: int, log_test: bool = True) -> dict:
    p = heat_problem(seed)
    obj = LoggedObjective(p, log_test)
    start = time.perf_counter()

    if method == "scipy L-BFGS-B":
        def fun(th: np.ndarray):
            f, g = obj(torch.from_numpy(th))
            return f, g.numpy()

        res = scipy.optimize.minimize(fun, p.theta0.numpy(), jac=True, method="L-BFGS-B",
                                      options={"maxcor": 10, "gtol": 1e-6, "ftol": 1e-15, "maxfun": BUDGET, "maxiter": BUDGET})
        theta = torch.from_numpy(res.x)
    else:
        theta = p.theta0.clone().requires_grad_(True)
        if method == "torch LBFGS":
            opt = torch.optim.LBFGS([theta], lr=1, max_iter=BUDGET, max_eval=BUDGET, history_size=10,
                                    tolerance_grad=1e-9, tolerance_change=1e-15, line_search_fn="strong_wolfe")
            steps = 1
        else:  # Adam, full batch
            opt = torch.optim.Adam([theta], lr=1e-3)
            steps = BUDGET

        def closure():
            opt.zero_grad()
            f, g = obj(theta.detach())
            theta.grad = g.clone()
            return torch.tensor(f)

        for _ in range(steps):
            opt.step(closure)
            if len(obj.rows) >= BUDGET:
                break
        theta = theta.detach()

    seconds = time.perf_counter() - start
    history = pd.DataFrame(obj.rows)
    return {"method": method, "seed": seed, "n_evals": len(obj.rows), "loss": p.obj(theta)[0], "seconds": seconds,
            "ms_per_eval": 1000 * seconds / len(obj.rows), **errors(p.obj, theta, p.test, p.scaler),
            **history_metrics(history), "history": history.to_dict("records") if seed == 0 else None}


def main():
    alpha = gd_best_step()
    configs = {
        "gd": ("gd", {"step": alpha, "max_evals": BUDGET}, 10),
        "gd_armijo": ("gd", {"step": 1.0, "line_search": "armijo", "max_evals": BUDGET}, 10),
        "lbfgs": ("lbfgs", {"max_evals": BUDGET}, 1),
    }
    ours = run_parallel(train_and_measure, [
        {"method": method, "seed": s, "config": cfg, "log_every": log_every, "keep_history": s == 0}
        for method, cfg, log_every in configs.values() for s in SEEDS
    ])
    ours["method"] = [LABELS[key] for key in configs for _ in SEEDS]
    refs = run_parallel(reference_run, [{"method": m, "seed": s} for m in ("scipy L-BFGS-B", "torch LBFGS", "Adam") for s in SEEDS])
    table = pd.concat([ours, refs], ignore_index=True)

    # Clean timings: seed 0, no test-error logging, best of 3 repeats.
    timing_jobs = [{"method": method, "seed": 0, "config": cfg, "log_every": 0} for method, cfg, _ in configs.values()] * 3
    timing = run_parallel(train_and_measure, timing_jobs, workers=1)
    timing["method"] = [LABELS[key] for key in configs] * 3
    ref_timing = run_parallel(reference_run, [{"method": m, "seed": 0, "log_test": False}
                                              for m in ("scipy L-BFGS-B", "torch LBFGS", "Adam")] * 3, workers=1)
    timing = pd.concat([timing, ref_timing])
    timing = timing.groupby("method").agg(ms_per_eval=("ms_per_eval", "min"), seconds=("seconds", "min"), n_evals=("n_evals", "first"))
    timing.to_csv(RESULTS / "e09_timing.csv")
    print(timing.to_string())

    columns = ["n_evals", "loss", "rmse_c", "max_err_c",
               "evals_to_loss_1e-05", "evals_to_rmse_0.5C", "evals_to_rmse_0.1C",
               "rmse_at_500", "rmse_at_2000", "rmse_at_20000"]
    table.drop(columns=["history", "theta"], errors="ignore").to_csv(RESULTS / "e09_comparison.csv", index=False)
    summary = iqr_summary(table, "method", columns)
    success = table.groupby("method")["evals_to_rmse_0.1C"].agg(lambda c: float(np.isfinite(c).mean()))
    summary["success_rate_0.1C"] = summary["method"].map(success)
    summary = summary.merge(timing["ms_per_eval"], left_on="method", right_index=True)
    summary["seconds_to_rmse_0.1C"] = summary["evals_to_rmse_0.1C_median"] * summary["ms_per_eval"] / 1000
    summary.to_csv(RESULTS / "e09_summary.csv", index=False)
    print(summary[["method", "n_evals_median", "evals_to_loss_1e-05_median", "evals_to_rmse_0.1C_median",
                   "success_rate_0.1C", "rmse_c_median", "max_err_c_median", "ms_per_eval", "seconds_to_rmse_0.1C"]].to_string(index=False))

    plot(table)


def plot(table: pd.DataFrame) -> None:
    fig, (ax_loss, ax_rmse) = plt.subplots(1, 2, figsize=(11, 4))
    for _, row in table[table["seed"] == 0].iterrows():
        history = pd.DataFrame(row["history"])
        ax_loss.loglog(history["n_evals"], history["loss"].cummin(), label=row["method"])
        logged = history.dropna(subset=["test_rmse_c"])
        ax_rmse.loglog(logged["n_evals"], logged["test_rmse_c"].cummin(), label=row["method"])
    ax_loss.set(xlabel="gradient evaluations", ylabel="best training loss so far (seed 0)")
    ax_rmse.set(xlabel="gradient evaluations", ylabel="best test RMSE so far (°C, seed 0)")
    for ax in (ax_loss, ax_rmse):
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "e09_comparison.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
