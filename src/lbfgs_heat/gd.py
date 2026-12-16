"""Gradient descent baselines: fixed step α, or the same line searches as L-BFGS.

GD + line search isolates the value of curvature information: it has the same step-size
control as L-BFGS but always moves along -g.
"""

import math
import time
from dataclasses import dataclass

import torch

from .lbfgs import Callback, Objective, _record
from .linesearch import LINE_SEARCHES
from .result import RunResult, StallDetector


@dataclass
class GDConfig:
    step: float = 0.1  # α for line_search="none", otherwise the first trial step
    line_search: str = "none"  # "none" (fixed α) | "armijo" | "wolfe"
    grad_tol: float = 1e-6
    max_iter: int = 1_000_000
    max_evals: int = 20_000
    f_tol: float = 1e-14
    stall_patience: int = 10


def gradient_descent(f: Objective, x0: torch.Tensor, cfg: GDConfig = GDConfig(), callback: Callback | None = None) -> RunResult:
    search = LINE_SEARCHES[cfg.line_search]
    stall = StallDetector(cfg.f_tol, cfg.stall_patience)

    x = x0.clone()
    fx, g = f(x)
    n_evals = 1
    start = time.perf_counter()
    history = [_record(0, n_evals, fx, g, start, callback, x)]
    status = "max_iter"
    trial = cfg.step

    for k in range(1, cfg.max_iter + 1):
        if g.norm().item() < cfg.grad_tol:
            status = "converged"
            break
        if n_evals >= cfg.max_evals:
            status = "max_evals"
            break

        ls = search(f, x, fx, g, -g, step=trial)
        n_evals += ls.n_evals
        if not ls.ok:
            status = "line_search_failed"
            break
        if cfg.line_search != "none":
            trial = 2 * ls.step  # start the next search a bit beyond the last accepted step

        stalled = stall.update(fx, ls.f)
        x, fx, g = x - ls.step * g, ls.f, ls.g
        history.append(_record(k, n_evals, fx, g, start, callback, x) | {"step": ls.step, "ls_evals": ls.n_evals})
        if not math.isfinite(fx):
            status = "diverged"
            break
        if stalled:
            status = "stalled"
            break

    return RunResult(x, fx, g.norm().item(), len(history) - 1, n_evals, status, time.perf_counter() - start, history)
