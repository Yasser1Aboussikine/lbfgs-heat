"""Shared pieces for the experiment scripts: paths, problem setup and running many jobs in parallel."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import torch

from lbfgs_heat import setup_torch
from lbfgs_heat.gd import GDConfig, gradient_descent
from lbfgs_heat.heat import Dataset, Scaler, make_splits
from lbfgs_heat.lbfgs import LBFGSConfig, lbfgs
from lbfgs_heat.metrics import centre_cooling_time, errors
from lbfgs_heat.model import MSEObjective, make_mlp

# parents[1] = two levels above this file = the root folder of the project.
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
# Create the output folders if they do not exist yet.
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

WORKERS = max(1, min(4, (os.cpu_count() or 2) // 4))  # each torch process reserves a lot of memory on Windows

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252, which cannot print α, η, ...


# Everything that one training run needs, grouped in one object.
@dataclass
class HeatProblem:
    obj: MSEObjective  # training loss
    val_obj: MSEObjective  # same network, validation data
    theta0: torch.Tensor
    train: Dataset
    test: Dataset
    scaler: Scaler


def heat_problem(
    seed: int = 0,
    n_train: int = 1000,
    noise_std: float = 0.0,
    scale_inputs: bool = True,
    widths: tuple[int, ...] = (2, 16, 16, 1),
    dtype: torch.dtype = torch.float64,
) -> HeatProblem:
    """Data and network for one run. `seed` controls both the training points and the initial weights."""
    # 1) the points, 2) the network, 3) the loss that links them.
    train, val, test, scaler = make_splits(n_train=n_train, noise_std=noise_std, seed=seed, scale_inputs=scale_inputs)
    model = make_mlp(widths, seed=seed).to(dtype)
    # dtype is float64 everywhere, except in the float32 test of E07.
    for data in (train, val, test):
        data.inputs, data.targets = data.inputs.to(dtype), data.targets.to(dtype)
    # Both objectives share the same network. val_obj measures the loss on points not used for training.
    obj = MSEObjective(model, train.inputs, train.targets)
    return HeatProblem(obj, MSEObjective(model, val.inputs, val.targets), obj.initial_point(), train, test, scaler)


# Why evaluations and not seconds: one evaluation = one forward + one backward pass on all the points.
# It is the dominant cost of every method and does not depend on the computer.
# The scaled loss is (error / 60 °C)², so a loss L corresponds to an RMSE of 60·√L °C.
LOSS_TARGETS = (1e-3, 1e-4, 1e-5)  # scaled MSE; 1e-5 ≈ 0.19 °C RMSE on the training points
RMSE_TARGETS = (1.0, 0.5, 0.1)  # °C on the test grid
BUDGET_CHECKPOINTS = (500, 2_000, 20_000)  # gradient evaluations, for equal-budget comparisons


def history_metrics(history: pd.DataFrame) -> dict:
    """Cost to reach each accuracy target, and accuracy reached within each budget.

    `history` needs columns n_evals and loss, and optionally test_rmse_c (may be logged sparsely).
    """
    # Two views of the same curve: cost to reach a given accuracy, and accuracy for a given cost.
    row = {f"evals_to_loss_{t:g}": first_reaching(history, "loss", t) for t in LOSS_TARGETS}
    row |= {f"loss_at_{b}": value_at(history, "loss", b) for b in BUDGET_CHECKPOINTS}
    # Keep only the iterations at which the test error was logged.
    if "test_rmse_c" in history:
        logged = history.dropna(subset=["test_rmse_c"])
        row |= {f"evals_to_rmse_{t:g}C": first_reaching(logged, "test_rmse_c", t) for t in RMSE_TARGETS}
        row |= {f"rmse_at_{b}": value_at(logged, "test_rmse_c", b) for b in BUDGET_CHECKPOINTS}
    return row


def train_and_measure(
    method: str,
    seed: int,
    config: dict | None = None,
    problem: dict | None = None,
    log_every: int = 1,
    keep_history: bool = False,
) -> dict:
    """Train one network with "lbfgs" or "gd" and return one row of metrics.

    config goes to LBFGSConfig / GDConfig, problem to heat_problem(). The test RMSE is logged
    every `log_every` iterations so the cost to reach an accuracy target can be measured
    (log_every=0 turns logging off, for clean timings).
    """
    # Same seed = same points and same starting weights for L-BFGS and GD, so they are directly comparable.
    p = heat_problem(seed, **(problem or {}))
    config = config or {}

    def log_test_error(k, theta):
        """Called by the optimiser at every iteration. The test error is only recorded, never used to train."""
        return {"test_rmse_c": errors(p.obj, theta, p.test, p.scaler)["rmse_c"]} if k % log_every == 0 else {}

    # log_every = 0 means no callback at all, so the timing measures only the optimiser.
    callback = log_test_error if log_every else None
    # `**config` passes the dictionary entries as named arguments, e.g. memory=5.
    if method == "lbfgs":
        result = lbfgs(p.obj, p.theta0, LBFGSConfig(**config), callback=callback)
    elif method == "gd":
        result = gradient_descent(p.obj, p.theta0, GDConfig(**config), callback=callback)
    else:
        raise ValueError(method)

    # Row 0 is the starting point, so the real iterations are the rows from 1 on.
    history = result.frame()
    steps = history.iloc[1:]
    # Everything that the tables of the report may need, in one flat dictionary (= one CSV line).
    row = {
        "method": method, "seed": seed, **config, **(problem or {}),
        "status": result.status, "n_iter": result.n_iter, "n_evals": result.n_evals,
        "loss": result.f, "grad_norm": result.grad_norm, "seconds": result.seconds,
        "ms_per_eval": 1000 * result.seconds / result.n_evals,
        "val_loss": p.val_obj(result.x)[0],
        **errors(p.obj, result.x, p.test, p.scaler),
        "cooling_time_s": centre_cooling_time(p.obj, result.x, p.scaler),
        "ls_evals_per_iter": steps["ls_evals"].mean() if len(steps) else float("nan"),
        **history_metrics(history),
    }
    # Health checks of L-BFGS: pairs refused, restarts, worst angle, and cases with sᵀy ≤ 0.
    if method == "lbfgs" and len(steps):
        row |= {
            "skipped_updates": int((~steps["stored"].astype(bool)).sum()),
            "restarts": int(steps["restarted"].astype(bool).sum()),
            "min_cos_angle": steps["cos_angle"].min(),
            "nonpositive_sy": int((steps["sy"] <= 0).sum()),
        }
    # The full curve is large, so it is kept only for the runs that will be plotted.
    if keep_history:
        row["history"] = history.to_dict("records")
        row["theta"] = result.x.tolist()
    return row


def gd_best_step() -> float:
    """Best fixed GD step chosen by E02."""
    # E02 saved its choice in this small file. GD always uses it, so GD is compared at its best.
    path = RESULTS / "e02_best_step.json"
    if not path.exists():
        raise SystemExit("Run experiments/e02_gd_tuning.py first: it picks the GD step used here.")
    return json.loads(path.read_text())["best_step"]


def run_parallel(fn: Callable[..., dict], jobs: list[dict], workers: int = WORKERS) -> pd.DataFrame:
    """Run fn(**job) for every job on several processes (one torch thread each) and collect the rows."""
    # Processes and not threads: each run is independent and has its own Python and its own PyTorch.
    # `initializer=setup_torch` gives every process double precision and one thread.
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=setup_torch) as pool:
        # pool.map returns the results in the same order as the jobs, whichever finishes first.
        for i, row in enumerate(pool.map(_call, [(fn, job) for job in jobs]), start=1):
            rows.append(row)
            print(f"[{i}/{len(jobs)}] " + ", ".join(f"{k}={_short(v)}" for k, v in row.items() if not isinstance(v, list)))
    return pd.DataFrame(rows)


def _call(fn_and_job):
    """Unpack one job. It must be a top-level function so that it can be sent to another process."""
    fn, job = fn_and_job
    return fn(**job)


def _short(v):
    """Three significant digits for the progress messages."""
    return f"{v:.3g}" if isinstance(v, float) else v


def first_reaching(history: pd.DataFrame, column: str, target: float) -> float:
    """Gradient evaluations needed until `column` first drops to `target` (inf if never)."""
    # Keep the iterations at or below the target. The first of them is the answer.
    # inf (and not an empty cell) keeps the medians correct when some runs never reach the target.
    hit = history[history[column] <= target]
    return float(hit["n_evals"].iloc[0]) if len(hit) else float("inf")


def value_at(history: pd.DataFrame, column: str, n_evals: int) -> float:
    """Last logged value of `column` within a budget of n_evals gradient evaluations."""
    # The last row that still fits in the budget and has a value.
    within = history[(history["n_evals"] <= n_evals) & history[column].notna()]
    return float(within[column].iloc[-1]) if len(within) else float("nan")


def status_counts(table: pd.DataFrame, by: str | list[str]) -> pd.Series:
    """How many runs ended with each stopping status, per group, e.g. {"converged": 4, "stalled": 1}."""
    return table.groupby(by)["status"].agg(lambda s: s.value_counts().to_dict())


def iqr_summary(table: pd.DataFrame, by: str | list[str], columns: list[str]) -> pd.DataFrame:
    """Median and interquartile range of each column per group, the format used in the report tables."""
    # 25 % of the runs are below q25 and 75 % are below q75. Median and quartiles are used because one
    # bad seed can ruin an average.
    grouped = table.groupby(by)[columns]
    out = pd.concat({"median": grouped.median(), "q25": grouped.quantile(0.25), "q75": grouped.quantile(0.75)}, axis=1)
    # Turn the two-level names (median, rmse_c) into simple ones: rmse_c_median.
    out.columns = [f"{col}_{stat}" for stat, col in out.columns]
    return out.reset_index()
