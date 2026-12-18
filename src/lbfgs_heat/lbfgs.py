"""Limited-memory BFGS, written from scratch.

Each iteration:
    1. p = -H·g, where H ≈ (∇²L)⁻¹ is never formed: the two-loop recursion applies it
       using only the last m pairs s = θ_{k+1} - θ_k and y = g_{k+1} - g_k.
    2. A line search picks the step η along p.
    3. The new pair (s, y) is stored only if sᵀy > 0 (curvature safeguard), which keeps H
       positive definite and so keeps p a descent direction.
"""

# ---------------------------------------------------------------------------------------------
# Notation used in this file (same letters as in the report and the slides)
#   x, θ   the weights of the network in one vector of length n (n = 337 for our network)
#   fx     the loss at x
#   g      the gradient at x: the slope of the loss with respect to each weight
#   p      the direction in which we move
#   η      the step length along p (called `step` in the code)
#   s      change of the weights in one iteration:   s = x_new - x_old = η·p
#   y      change of the gradient in one iteration:  y = g_new - g_old
#   ρ      1 / (yᵀs), a scaling number used by every BFGS formula
#   H      approximation of the INVERSE Hessian. It is never built here, only applied to a vector
# `@` is Python's matrix product. Between two vectors it is the dot product, so `s @ y` is sᵀy.
# ---------------------------------------------------------------------------------------------
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import torch

from .linesearch import LINE_SEARCHES, LineSearchResult
from .result import RunResult, StallDetector

# The optimiser knows nothing about heat or neural networks. It only needs a function that takes
# the weights and returns (loss, gradient), so the same code also solves the test problems.
Objective = Callable[[torch.Tensor], tuple[float, torch.Tensor]]
# Optional function called after each iteration to log something extra, such as the test error.
Callback = Callable[[int, torch.Tensor], dict]


# All the settings of the method in one place. The defaults are the ones used in the report.
@dataclass
class LBFGSConfig:
    # More pairs give a better picture of the curvature but cost more memory and work (E04 tests m).
    memory: int = 10  # m, number of stored (s, y) pairs
    # η0 = 1 is the natural choice: if H were the exact inverse Hessian, p would be the Newton step
    # and a full step of length 1 would land on the minimum of the local quadratic model.
    initial_step: float = 1.0  # η0, first trial step of each line search
    # "wolfe" is the normal setting. The two others exist to show what goes wrong (experiment E08).
    line_search: str = "wolfe"  # "wolfe" | "armijo" | "none"
    # At a minimum the gradient is zero, so a very small gradient means that we have arrived.
    grad_tol: float = 1e-6  # ε, stop when ‖∇L‖₂ < ε
    # Two safety limits so that a run always ends. Evaluations are the fair cost measure, because one
    # iteration may need several of them during the line search.
    max_iter: int = 10_000
    max_evals: int = 20_000
    # The safeguard: throw away a pair (s, y) that does not show positive curvature.
    # The test is relative (compared with ‖s‖‖y‖), so it does not depend on the units of the problem.
    curvature_guard: bool = True
    curvature_eps: float = 1e-10  # keep the pair only if sᵀy > eps·‖s‖‖y‖
    restarts: bool = True  # fall back to steepest descent on an uphill direction or a failed line search
    # Stop as "stalled" after `stall_patience` iterations in a row in which the loss changed by less
    # than about 1e-14: at that level only round-off is left and more work would not help.
    f_tol: float = 1e-14
    stall_patience: int = 10


def two_loop(g: torch.Tensor, S: deque, Y: deque) -> torch.Tensor:
    """Return H·g, where H is the L-BFGS inverse-Hessian approximation built from the pairs in S, Y.

    The starting matrix is H0 = γI with γ = sᵀy / yᵀy from the newest pair, which gives
    steps of the right size so that η = 1 is usually accepted.
    """
    # BFGS would compute H·g with an n×n matrix H, updated at each iteration by
    #     H_new = (I - ρ·s·yᵀ) · H · (I - ρ·y·sᵀ) + ρ·s·sᵀ
    # Replacing H by its own formula m times leaves only products of vectors (the stored s and y) with
    # the starting matrix H0 in the middle. The two loops evaluate that long product applied to g, from
    # right to left, so no matrix ever appears:
    #     first loop   applies the (I - ρ·y·sᵀ) factors to g, which gives q
    #     middle       multiplies by H0 = γI, which gives r = γ·q
    #     second loop  applies the (I - ρ·s·yᵀ) factors and adds the ρ·s·sᵀ terms, which gives r = H·g
    # Cost: about 4·m·n multiplications instead of n² for the matrix version.
    # q starts as a copy of the gradient: the loop modifies q, and g itself must stay intact.
    q = g.clone()
    # (ρ, α) of each pair, kept because the second loop needs them again.
    alphas = []
    # ----- First loop: from the newest pair to the oldest ------------------------------------------
    for s, y in reversed(list(zip(S, Y))):  # newest to oldest
        # yᵀs is positive for every stored pair (safeguard), so there is no division by zero here.
        rho = 1.0 / (y @ s)
        # α measures how much of q lies along the move s.
        alpha = rho * (s @ q)
        # Remove from q the part of the gradient that this pair already explains.
        q -= alpha * y
        # After the loop this list goes from the newest pair to the oldest.
        alphas.append((rho, alpha))

    # ----- Middle: the starting matrix H0 = γI -----------------------------------------------------
    # S[-1] and Y[-1] are the newest pair. γ = sᵀy / yᵀy is the single number for which γ·y is as close
    # as possible to s, so it behaves like 1 / curvature and gives the step the right size.
    # With no pair yet (first iteration) γ = 1: then H = I and the direction is plain steepest descent.
    gamma = (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) if S else 1.0
    # Multiplying by the matrix γI is the same as multiplying by the number γ.
    r = gamma * q

    # ----- Second loop: from the oldest pair to the newest -----------------------------------------
    # `reversed(alphas)` puts the saved numbers in the same order as the pairs (oldest first).
    for (s, y), (rho, alpha) in zip(zip(S, Y), reversed(alphas)):  # oldest to newest
        # β plays the same role as α, but for r.
        beta = rho * (y @ r)
        # Add the correction learned from this pair. It is always a multiple of the move s.
        r += (alpha - beta) * s
    # r is now H·g. The caller puts the minus sign: p = -H·g.
    return r


def lbfgs(f: Objective, x0: torch.Tensor, cfg: LBFGSConfig = LBFGSConfig(), callback: Callback | None = None) -> RunResult:
    """Minimise f starting from x0. `callback(k, x)` may return extra values to log (e.g. test error)."""
    # ----- Preparation -----------------------------------------------------------------------------
    # Turn the name ("wolfe", "armijo" or "none") into the matching function of linesearch.py.
    search = LINE_SEARCHES[cfg.line_search]
    # The memory of the method. A deque with maxlen=m drops its oldest element by itself when a new
    # one is added, which is exactly "keep the last m pairs".
    S: deque = deque(maxlen=cfg.memory)
    Y: deque = deque(maxlen=cfg.memory)
    # Counts how many iterations in a row the loss has not really changed.
    stall = StallDetector(cfg.f_tol, cfg.stall_patience)

    # Work on a copy so that the caller's starting point is not modified.
    x = x0.clone()
    # One call gives the loss and the gradient at the start, so the evaluation counter starts at 1.
    fx, g = f(x)
    n_evals = 1
    # The clock starts here.
    start = time.perf_counter()
    # One dictionary per iteration. Row 0 is the starting point.
    history = [_record(0, n_evals, fx, g, start, callback, x)]
    # Assume the worst. It is replaced below when the run stops for another reason.
    status = "max_iter"

    # ----- Main loop: one pass = one update of all the weights --------------------------------------
    for k in range(1, cfg.max_iter + 1):
        # ‖g‖₂, the length of the gradient. `.item()` turns a one-element tensor into a Python number.
        g_norm = g.norm().item()
        # Stopping test 1: the slope is almost zero, so we are at a stationary point. Success.
        if g_norm < cfg.grad_tol:
            status = "converged"
            break
        # Stopping test 2: the evaluation budget is used up. It is checked once per iteration, so the last
        # line search may go a few evaluations over it.
        if n_evals >= cfg.max_evals:
            status = "max_evals"
            break

        # STEP 1: the direction. Minus sign because g points uphill and we want to go downhill.
        p = -two_loop(g, S, Y)
        # Safety check: p must point downhill (gᵀp < 0). If it does not, the curvature memory is wrong, so
        # forget it and use -g, which always points downhill.
        restarted = cfg.restarts and not _is_descent(g, p)
        if restarted:  # should not happen with the safeguard on, but never step uphill
            # The memory is emptied because it produced a bad direction.
            S.clear()
            Y.clear()
            p = -g

        # STEP 2: the step length. The line search tries values of η along p, starting from η0, and returns
        # the accepted η together with the loss and the gradient at the new point.
        ls = search(f, x, fx, g, p, step=_first_trial_step(cfg, S, g_norm))
        # Every trial of the line search is one loss + gradient evaluation, so it is counted.
        n_evals += ls.n_evals
        # The line search found no acceptable step. Before giving up, try once more along -g. This is not
        # done when p was already -g because of a restart, since the result would be the same.
        if not ls.ok and not restarted and cfg.restarts:
            # One retry along steepest descent with a fresh memory before giving up.
            S.clear()
            Y.clear()
            p = -g
            restarted = True
            retry = search(f, x, fx, g, p, step=_first_trial_step(cfg, S, g_norm))
            n_evals += retry.n_evals
            # Keep the result of the retry, but count the evaluations of both attempts.
            ls = LineSearchResult(retry.step, retry.f, retry.g, ls.n_evals + retry.n_evals, retry.ok)
        # Even the steepest-descent direction failed: the loss cannot be lowered in a measurable way.
        # This usually means that round-off dominates, or that the gradients are noisy (mini-batches).
        if not ls.ok:
            status = "line_search_failed"
            break

        # STEP 3: learn the curvature from the move that we have just chosen.
        s = ls.step * p
        # ls.g is the gradient at the new point. The line search has already computed it, so y is free.
        y = ls.g - g
        # sᵀy > 0 means that the slope increased along the move, so the loss curves upwards there.
        # This is the condition that keeps H positive definite and therefore p = -H·g downhill.
        sy = (s @ y).item()
        # With the safeguard: keep the pair only if sᵀy is clearly positive.
        # Without it (experiment E08 only): keep everything except sᵀy = 0, which would divide by zero.
        stored = sy > cfg.curvature_eps * s.norm().item() * y.norm().item() if cfg.curvature_guard else sy != 0
        if stored:
            # The newest pair goes to the right end. If m pairs are already stored, the oldest one leaves.
            S.append(s)
            Y.append(y)

        # Measurements used in the report to check that the method behaves as the theory says.
        diagnostics = {
            # accepted η
            "step": ls.step,
            # evaluations used by the line search in this iteration (1 = the first trial was accepted)
            "ls_evals": ls.n_evals,
            # cosine of the angle between p and -g: 1 = steepest descent, 0 = no progress possible
            "cos_angle": _cos_angle(g, p),
            # the curvature seen along the move, and whether the pair was kept
            "sy": sy,
            "stored": stored,
            # True if this iteration fell back to steepest descent
            "restarted": restarted,
        }
        # Compare the old and the new loss before they are overwritten on the next line.
        stalled = stall.update(fx, ls.f)
        # STEP 4: move. The new loss and gradient come from the line search and are not computed again.
        x, fx, g = x + s, ls.f, ls.g
        # `|` merges two dictionaries: the standard columns plus the diagnostics of this iteration.
        history.append(_record(k, n_evals, fx, g, start, callback, x) | diagnostics)
        # Stopping test 3: the loss became infinite or NaN. Only possible without a real line search.
        if not math.isfinite(fx):
            status = "diverged"
            break
        # Stopping test 4: the loss has not really changed for several iterations.
        if stalled:
            status = "stalled"
            break

    # history also contains the starting point, so the number of iterations is its length minus 1.
    return RunResult(x, fx, g.norm().item(), len(history) - 1, n_evals, status, time.perf_counter() - start, history)


def _first_trial_step(cfg: LBFGSConfig, S: deque, g_norm: float) -> float:
    # With an empty memory p = -g, so cap the first step length at η0 instead of η0·‖g‖.
    # Once pairs are stored, γ gives p a sensible length, so η0 = 1 is a good first guess.
    return cfg.initial_step if S else cfg.initial_step * min(1.0, 1.0 / g_norm)


def _is_descent(g: torch.Tensor, p: torch.Tensor) -> bool:
    # gᵀp is the slope of the loss when we start moving along p. Negative = downhill.
    # A NaN or infinite value is refused too, because it would make every later number NaN.
    slope = (g @ p).item()
    return math.isfinite(slope) and slope < 0


def _cos_angle(g: torch.Tensor, p: torch.Tensor) -> float:
    """cos θ between -g and p. Zoutendijk's theorem needs it bounded away from zero."""
    # Usual formula: cos(angle) = aᵀb / (‖a‖·‖b‖), with a = -g and b = p.
    return (-(g @ p) / (g.norm() * p.norm())).item()


def _record(k, n_evals, fx, g, start, callback, x) -> dict:
    """One row of the log: where we are and how much it has cost so far."""
    row = {"iter": k, "n_evals": n_evals, "loss": fx, "grad_norm": g.norm().item(), "time": time.perf_counter() - start}
    # Extra measurements asked for by the experiment (for example the test error in °C).
    if callback is not None:
        row |= callback(k, x)
    return row
