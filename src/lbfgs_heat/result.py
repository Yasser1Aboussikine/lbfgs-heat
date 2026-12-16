"""What every optimiser returns: the final point, why it stopped, and a per-iteration log."""

from dataclasses import dataclass, field

import pandas as pd
import torch


@dataclass
class RunResult:
    x: torch.Tensor
    f: float
    grad_norm: float
    n_iter: int
    n_evals: int  # gradient evaluations, the main cost measure
    status: str  # converged | stalled | max_iter | max_evals | line_search_failed | diverged
    seconds: float
    history: list[dict] = field(default_factory=list)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)


class StallDetector:
    """Flags a run whose loss has stopped changing (relative change ≤ f_tol) for `patience` iterations."""

    def __init__(self, f_tol: float, patience: int):
        self.f_tol = f_tol
        self.patience = patience
        self.count = 0

    def update(self, f_old: float, f_new: float) -> bool:
        tiny_change = abs(f_old - f_new) <= self.f_tol * max(abs(f_old), abs(f_new), 1.0)
        self.count = self.count + 1 if tiny_change else 0
        return self.count >= self.patience
