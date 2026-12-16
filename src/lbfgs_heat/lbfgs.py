"""Limited-memory BFGS, written from scratch.

Each iteration:
    1. p = -H·g, where H ≈ (∇²L)⁻¹ is never formed: the two-loop recursion applies it
       using only the last m pairs s = θ_{k+1} - θ_k and y = g_{k+1} - g_k.
    2. A line search picks the step η along p.
    3. The new pair (s, y) is stored only if sᵀy > 0 (curvature safeguard), which keeps H
       positive definite and so keeps p a descent direction.
"""

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import torch

from .linesearch import LINE_SEARCHES, LineSearchResult
from .result import RunResult, StallDetector

Objective = Callable[[torch.Tensor], tuple[float, torch.Tensor]]
Callback = Callable[[int, torch.Tensor], dict]


@dataclass
class LBFGSConfig:
    memory: int = 10  # m, number of stored (s, y) pairs
    initial_step: float = 1.0  # η0, first trial step of each line search
    line_search: str = "wolfe"  # "wolfe" | "armijo" | "none"
    grad_tol: float = 1e-6  # ε, stop when ‖∇L‖₂ < ε
    max_iter: int = 10_000
    max_evals: int = 20_000
    curvature_guard: bool = True
    curvature_eps: float = 1e-10  # keep the pair only if sᵀy > eps·‖s‖‖y‖
    restarts: bool = True  # fall back to steepest descent on an uphill direction or a failed line search
    f_tol: float = 1e-14
    stall_patience: int = 10


def two_loop(g: torch.Tensor, S: deque, Y: deque) -> torch.Tensor:
    """Return H·g, where H is the L-BFGS inverse-Hessian approximation built from the pairs in S, Y.

    The starting matrix is H0 = γI with γ = sᵀy / yᵀy from the newest pair, which gives
    steps of the right size so that η = 1 is usually accepted.
    """
    q = g.clone()
    alphas = []
    for s, y in reversed(list(zip(S, Y))):  # newest to oldest
        rho = 1.0 / (y @ s)
        alpha = rho * (s @ q)
        q -= alpha * y
        alphas.append((rho, alpha))

    gamma = (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) if S else 1.0
    r = gamma * q

    for (s, y), (rho, alpha) in zip(zip(S, Y), reversed(alphas)):  # oldest to newest
        beta = rho * (y @ r)
        r += (alpha - beta) * s
    return r


def lbfgs(f: Objective, x0: torch.Tensor, cfg: LBFGSConfig = LBFGSConfig(), callback: Callback | None = None) -> RunResult:
    """Minimise f starting from x0. `callback(k, x)` may return extra values to log (e.g. test error)."""
    search = LINE_SEARCHES[cfg.line_search]
    S: deque = deque(maxlen=cfg.memory)
    Y: deque = deque(maxlen=cfg.memory)
    stall = StallDetector(cfg.f_tol, cfg.stall_patience)

    x = x0.clone()
    fx, g = f(x)
    n_evals = 1
    start = time.perf_counter()
    history = [_record(0, n_evals, fx, g, start, callback, x)]
    status = "max_iter"

    for k in range(1, cfg.max_iter + 1):
        g_norm = g.norm().item()
        if g_norm < cfg.grad_tol:
            status = "converged"
            break
        if n_evals >= cfg.max_evals:
            status = "max_evals"
            break

        p = -two_loop(g, S, Y)
        restarted = cfg.restarts and not _is_descent(g, p)
        if restarted:  # should not happen with the safeguard on, but never step uphill
            S.clear()
            Y.clear()
            p = -g

        ls = search(f, x, fx, g, p, step=_first_trial_step(cfg, S, g_norm))
        n_evals += ls.n_evals
        if not ls.ok and not restarted and cfg.restarts:
            # One retry along steepest descent with a fresh memory before giving up.
            S.clear()
            Y.clear()
            p = -g
            restarted = True
            retry = search(f, x, fx, g, p, step=_first_trial_step(cfg, S, g_norm))
            n_evals += retry.n_evals
            ls = LineSearchResult(retry.step, retry.f, retry.g, ls.n_evals + retry.n_evals, retry.ok)
        if not ls.ok:
            status = "line_search_failed"
            break

        s = ls.step * p
        y = ls.g - g
        sy = (s @ y).item()
        stored = sy > cfg.curvature_eps * s.norm().item() * y.norm().item() if cfg.curvature_guard else sy != 0
        if stored:
            S.append(s)
            Y.append(y)

        diagnostics = {
            "step": ls.step,
            "ls_evals": ls.n_evals,
            "cos_angle": _cos_angle(g, p),
            "sy": sy,
            "stored": stored,
            "restarted": restarted,
        }
        stalled = stall.update(fx, ls.f)
        x, fx, g = x + s, ls.f, ls.g
        history.append(_record(k, n_evals, fx, g, start, callback, x) | diagnostics)
        if not math.isfinite(fx):
            status = "diverged"
            break
        if stalled:
            status = "stalled"
            break

    return RunResult(x, fx, g.norm().item(), len(history) - 1, n_evals, status, time.perf_counter() - start, history)


def _first_trial_step(cfg: LBFGSConfig, S: deque, g_norm: float) -> float:
    # With an empty memory p = -g, so cap the first step length at η0 instead of η0·‖g‖.
    return cfg.initial_step if S else cfg.initial_step * min(1.0, 1.0 / g_norm)


def _is_descent(g: torch.Tensor, p: torch.Tensor) -> bool:
    slope = (g @ p).item()
    return math.isfinite(slope) and slope < 0


def _cos_angle(g: torch.Tensor, p: torch.Tensor) -> float:
    """cos θ between -g and p. Zoutendijk's theorem needs it bounded away from zero."""
    return (-(g @ p) / (g.norm() * p.norm())).item()


def _record(k, n_evals, fx, g, start, callback, x) -> dict:
    row = {"iter": k, "n_evals": n_evals, "loss": fx, "grad_norm": g.norm().item(), "time": time.perf_counter() - start}
    if callback is not None:
        row |= callback(k, x)
    return row
