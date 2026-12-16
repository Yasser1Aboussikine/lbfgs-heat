"""Shared pieces for the experiment scripts: paths, problem setup and running many jobs in parallel."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import torch

from lbfgs_heat import setup_torch
from lbfgs_heat.heat import Dataset, Scaler, make_splits
from lbfgs_heat.model import MSEObjective, make_mlp

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

WORKERS = max(1, min(8, (os.cpu_count() or 2) // 2))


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
    train, val, test, scaler = make_splits(n_train=n_train, noise_std=noise_std, seed=seed, scale_inputs=scale_inputs)
    model = make_mlp(widths, seed=seed).to(dtype)
    for data in (train, val, test):
        data.inputs, data.targets = data.inputs.to(dtype), data.targets.to(dtype)
    obj = MSEObjective(model, train.inputs, train.targets)
    return HeatProblem(obj, MSEObjective(model, val.inputs, val.targets), obj.initial_point(), train, test, scaler)


def gd_best_step() -> float:
    """Best fixed GD step chosen by E02."""
    path = RESULTS / "e02_best_step.json"
    if not path.exists():
        raise SystemExit("Run experiments/e02_gd_tuning.py first: it picks the GD step used here.")
    return json.loads(path.read_text())["best_step"]


def run_parallel(fn: Callable[..., dict], jobs: list[dict], workers: int = WORKERS) -> pd.DataFrame:
    """Run fn(**job) for every job on several processes (one torch thread each) and collect the rows."""
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=setup_torch) as pool:
        for i, row in enumerate(pool.map(_call, [(fn, job) for job in jobs]), start=1):
            rows.append(row)
            print(f"[{i}/{len(jobs)}] " + ", ".join(f"{k}={_short(v)}" for k, v in row.items() if not isinstance(v, list)))
    return pd.DataFrame(rows)


def _call(fn_and_job):
    fn, job = fn_and_job
    return fn(**job)


def _short(v):
    return f"{v:.3g}" if isinstance(v, float) else v


def first_reaching(history: pd.DataFrame, column: str, target: float) -> float:
    """Gradient evaluations needed until `column` first drops to `target` (inf if never)."""
    hit = history[history[column] <= target]
    return float(hit["n_evals"].iloc[0]) if len(hit) else float("inf")


def value_at(history: pd.DataFrame, column: str, n_evals: int) -> float:
    """Last logged value of `column` within a budget of n_evals gradient evaluations."""
    within = history[(history["n_evals"] <= n_evals) & history[column].notna()]
    return float(within[column].iloc[-1]) if len(within) else float("nan")


def iqr_summary(table: pd.DataFrame, by: str | list[str], columns: list[str]) -> pd.DataFrame:
    """Median and interquartile range of each column per group, the format used in the report tables."""
    grouped = table.groupby(by)[columns]
    out = pd.concat({"median": grouped.median(), "q25": grouped.quantile(0.25), "q75": grouped.quantile(0.75)}, axis=1)
    out.columns = [f"{col}_{stat}" for stat, col in out.columns]
    return out.reset_index()
