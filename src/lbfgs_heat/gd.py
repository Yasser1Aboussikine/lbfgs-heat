"""Gradient descent baselines: fixed step α, or the same line searches as L-BFGS.

GD + line search isolates the value of curvature information: it has the same step-size
control as L-BFGS but always moves along -g.
"""

# The structure is the same as in lbfgs.py on purpose: same stopping tests, same counting of the
# evaluations and same log, so that the comparison between the two methods is fair.
# The only real difference is the direction: -g here, -H·g for L-BFGS.
import math
import time
from dataclasses import dataclass

import torch

from .lbfgs import Callback, Objective, _record
from .linesearch import LINE_SEARCHES
from .result import RunResult, StallDetector


# Settings of gradient descent. `step` is the learning rate α of the slides.
@dataclass
class GDConfig:
    step: float = 0.1  # α for line_search="none", otherwise the first trial step
    line_search: str = "none"  # "none" (fixed α) | "armijo" | "wolfe"
    # Same stopping tolerances as LBFGSConfig.
    grad_tol: float = 1e-6
    max_iter: int = 1_000_000
    max_evals: int = 20_000
    f_tol: float = 1e-14
    stall_patience: int = 10


def gradient_descent(f: Objective, x0: torch.Tensor, cfg: GDConfig = GDConfig(), callback: Callback | None = None) -> RunResult:
    """Minimise f with x_new = x - α·g, where α is fixed or chosen by a line search."""
    # With "none", `search` simply evaluates f at the fixed step and accepts it.
    search = LINE_SEARCHES[cfg.line_search]
    stall = StallDetector(cfg.f_tol, cfg.stall_patience)

    # Work on a copy of the starting point.
    x = x0.clone()
    # Loss and gradient at the start: one evaluation.
    fx, g = f(x)
    n_evals = 1
    start = time.perf_counter()
    history = [_record(0, n_evals, fx, g, start, callback, x)]
    # Default reason for stopping, replaced below if another one applies.
    status = "max_iter"
    # First step to try: the fixed α, or the first guess of the line search.
    trial = cfg.step

    for k in range(1, cfg.max_iter + 1):
        # Stop when the slope is almost zero.
        if g.norm().item() < cfg.grad_tol:
            status = "converged"
            break
        # Stop when the evaluation budget is used up. GD usually stops here on the heat problem.
        if n_evals >= cfg.max_evals:
            status = "max_evals"
            break

        # The direction is simply -g, the steepest way down at this point. No curvature is used.
        ls = search(f, x, fx, g, -g, step=trial)
        n_evals += ls.n_evals
        # Only possible with a real line search: no step along -g lowers the loss enough.
        if not ls.ok:
            status = "line_search_failed"
            break
        # Doubling lets the step grow again when the valley gets wider. It is needed because GD has no γ
        # to guess the right scale. The line search shortens the step if it became too long.
        if cfg.line_search != "none":
            trial = 2 * ls.step  # start the next search a bit beyond the last accepted step

        # Must be called before fx is overwritten.
        stalled = stall.update(fx, ls.f)
        # The update x_new = x - α·g. All three right-hand sides use the OLD x and g.
        x, fx, g = x - ls.step * g, ls.f, ls.g
        # Same log columns as L-BFGS, so that the curves can be drawn on the same axes.
        history.append(_record(k, n_evals, fx, g, start, callback, x) | {"step": ls.step, "ls_evals": ls.n_evals})
        # A fixed step above 2/λ_max makes the error grow at each step until the loss overflows.
        if not math.isfinite(fx):
            status = "diverged"
            break
        # The loss has not really changed for several iterations.
        if stalled:
            status = "stalled"
            break

    # history also contains the starting point, hence the -1.
    return RunResult(x, fx, g.norm().item(), len(history) - 1, n_evals, status, time.perf_counter() - start, history)
