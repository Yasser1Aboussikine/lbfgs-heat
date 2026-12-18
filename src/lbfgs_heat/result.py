"""What every optimiser returns: the final point, why it stopped, and a per-iteration log."""

from dataclasses import dataclass, field

import pandas as pd
import torch


# L-BFGS and gradient descent both return this object, so the experiments treat them the same way.
# Meaning of `status`:
#   converged           ‖g‖ went below the tolerance
#   stalled             the loss stopped changing (round-off level)
#   max_iter/max_evals  a budget was used up
#   line_search_failed  no step lowers the loss enough
#   diverged            the loss became infinite or NaN
@dataclass
class RunResult:
    # final weights
    x: torch.Tensor
    # final loss
    f: float
    # length of the final gradient
    grad_norm: float
    # number of weight updates
    n_iter: int
    n_evals: int  # gradient evaluations, the main cost measure
    status: str  # converged | stalled | max_iter | max_evals | line_search_failed | diverged
    # wall-clock time
    seconds: float
    # one dictionary per iteration (default_factory gives each result its own new list)
    history: list[dict] = field(default_factory=list)

    def frame(self) -> pd.DataFrame:
        """The history as a table: one row per iteration, one column per quantity."""
        return pd.DataFrame(self.history)


class StallDetector:
    """Flags a run whose loss has stopped changing (relative change ≤ f_tol) for `patience` iterations."""

    def __init__(self, f_tol: float, patience: int):
        self.f_tol = f_tol
        self.patience = patience
        self.count = 0

    def update(self, f_old: float, f_new: float) -> bool:
        """Give it the loss before and after an iteration. Returns True when the run should stop."""
        # Relative change when |f| > 1, absolute change when |f| < 1 (that is the role of the 1.0).
        tiny_change = abs(f_old - f_new) <= self.f_tol * max(abs(f_old), abs(f_new), 1.0)
        # One real change is enough to start counting again from zero: we want `patience` in a row.
        self.count = self.count + 1 if tiny_change else 0
        return self.count >= self.patience
