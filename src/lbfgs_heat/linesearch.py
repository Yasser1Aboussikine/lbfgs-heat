"""Line searches along a descent direction p from the point x.

All of them share one signature: search(f, x, fx, gx, p, step) -> LineSearchResult,
where `step` is the first trial step η0. The gradient at the accepted point is returned
too, so the optimiser never has to evaluate it again.
"""

import math
from dataclasses import dataclass
from typing import Callable

import torch

Objective = Callable[[torch.Tensor], tuple[float, torch.Tensor]]


@dataclass
class LineSearchResult:
    step: float
    f: float
    g: torch.Tensor
    n_evals: int
    ok: bool


def fixed_step(f: Objective, x, fx, gx, p, step=1.0, **_) -> LineSearchResult:
    """No line search: always accept the given step. Used only to show what goes wrong without one."""
    f_new, g_new = f(x + step * p)
    return LineSearchResult(step, f_new, g_new, 1, True)


def armijo_backtracking(f: Objective, x, fx, gx, p, step=1.0, c1=1e-4, shrink=0.5, max_evals=30) -> LineSearchResult:
    """Halve the step until the sufficient-decrease (Armijo) condition holds:
    f(x + ηp) ≤ f(x) + c1·η·∇f(x)ᵀp
    """
    slope = (gx @ p).item()
    for n in range(1, max_evals + 1):
        f_new, g_new = f(x + step * p)
        if math.isfinite(f_new) and f_new <= fx + c1 * step * slope:
            return LineSearchResult(step, f_new, g_new, n, True)
        step *= shrink
    return LineSearchResult(step, f_new, g_new, max_evals, False)


def strong_wolfe(
    f: Objective, x, fx, gx, p, step=1.0, c1=1e-4, c2=0.9, max_step=1e10, max_evals=25
) -> LineSearchResult:
    """Find η satisfying the strong Wolfe conditions (Nocedal & Wright, Algorithms 3.5 and 3.6):

        sufficient decrease:  φ(η) ≤ φ(0) + c1·η·φ'(0)
        curvature:            |φ'(η)| ≤ c2·|φ'(0)|

    where φ(η) = f(x + ηp). The curvature condition guarantees sᵀy > 0, which keeps the
    L-BFGS matrix positive definite.

    Phase 1 grows the step until an interval [lo, hi] is known to contain an acceptable step.
    Phase 2 ("zoom") shrinks that interval using cubic interpolation.
    """
    slope0 = (gx @ p).item()
    n_evals = 0

    def phi(eta: float) -> tuple[float, float, torch.Tensor, float]:
        nonlocal n_evals
        n_evals += 1
        f_eta, g_eta = f(x + eta * p)
        return eta, f_eta, g_eta, (g_eta @ p).item()

    def sufficient_decrease(eta: float, f_eta: float) -> bool:
        return math.isfinite(f_eta) and f_eta <= fx + c1 * eta * slope0

    def curvature_ok(d_eta: float) -> bool:
        return abs(d_eta) <= -c2 * slope0

    def zoom(lo, hi) -> LineSearchResult:
        # lo: point with sufficient decrease and the lowest f found so far; hi: the other end.
        while n_evals < max_evals:
            eta = _safeguarded_cubic(lo, hi)
            if eta is None:
                break
            trial = phi(eta)
            _, f_eta, g_eta, d_eta = trial
            if not sufficient_decrease(eta, f_eta) or f_eta >= lo[1]:
                hi = trial
            else:
                if curvature_ok(d_eta):
                    return LineSearchResult(eta, f_eta, g_eta, n_evals, True)
                if d_eta * (hi[0] - lo[0]) >= 0:
                    hi = lo
                lo = trial
        return LineSearchResult(lo[0], lo[1], lo[2], n_evals, False)

    prev = (0.0, fx, gx, slope0)
    eta = step
    while n_evals < max_evals:
        trial = phi(eta)
        _, f_eta, g_eta, d_eta = trial
        if not sufficient_decrease(eta, f_eta) or (n_evals > 1 and f_eta >= prev[1]):
            return zoom(prev, trial)
        if curvature_ok(d_eta):
            return LineSearchResult(eta, f_eta, g_eta, n_evals, True)
        if d_eta >= 0:
            return zoom(trial, prev)
        prev = trial
        eta = min(2 * eta, max_step)
    return LineSearchResult(prev[0], prev[1], prev[2], n_evals, False)


def _safeguarded_cubic(lo, hi) -> float | None:
    """Minimiser of the cubic through (η, φ, φ') at both ends, kept away from the ends.

    Falls back to bisection when the cubic is unusable. Returns None if the interval has collapsed.
    """
    a, fa, _, da = lo
    b, fb, _, db = hi
    left, right = min(a, b), max(a, b)
    width = right - left
    if width <= 1e-16 * max(1.0, right):
        return None

    eta = None
    if all(map(math.isfinite, (fa, fb, da, db))):
        d1 = da + db - 3 * (fa - fb) / (a - b)
        disc = d1 * d1 - da * db
        if disc >= 0:
            d2 = math.copysign(math.sqrt(disc), b - a)
            denom = db - da + 2 * d2
            if denom != 0:
                eta = b - (b - a) * (db + d2 - d1) / denom

    margin = 0.1 * width
    if eta is None or not math.isfinite(eta) or not (left + margin <= eta <= right - margin):
        eta = 0.5 * (a + b)
    return eta


LINE_SEARCHES = {"wolfe": strong_wolfe, "armijo": armijo_backtracking, "none": fixed_step}
