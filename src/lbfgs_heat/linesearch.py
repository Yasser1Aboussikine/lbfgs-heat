"""Line searches along a descent direction p from the point x.

All of them share one signature: search(f, x, fx, gx, p, step) -> LineSearchResult,
where `step` is the first trial step η0. The gradient at the accepted point is returned
too, so the optimiser never has to evaluate it again.
"""

# ---------------------------------------------------------------------------------------------
# The question answered here: the direction p is known, how far should we go along it?
# Moving along p turns the loss into a function of ONE number, the step η:
#     φ(η)  = f(x + η·p)          the loss after a step of length η
#     φ'(η) = ∇f(x + η·p)ᵀ·p      its slope
# φ'(0) is negative because p points downhill. We do not look for the exact minimum of φ, which
# would be expensive. We only want a step that is good enough, and the Wolfe conditions say what
# "good enough" means. Each trial of η costs one evaluation of the loss and the gradient.
# ---------------------------------------------------------------------------------------------
import math
from dataclasses import dataclass
from typing import Callable

import torch

Objective = Callable[[torch.Tensor], tuple[float, torch.Tensor]]


# What a line search gives back to the optimiser.
@dataclass
class LineSearchResult:
    # the chosen step η
    step: float
    # the loss at the new point
    f: float
    # the gradient at the new point
    g: torch.Tensor
    # how many loss + gradient evaluations were needed
    n_evals: int
    # False if no acceptable step was found
    ok: bool


def fixed_step(f: Objective, x, fx, gx, p, step=1.0, **_) -> LineSearchResult:
    """No line search: always accept the given step. Used only to show what goes wrong without one."""
    # One evaluation, no test at all: ok is always True, even if the loss went up.
    f_new, g_new = f(x + step * p)
    return LineSearchResult(step, f_new, g_new, 1, True)


def armijo_backtracking(f: Objective, x, fx, gx, p, step=1.0, c1=1e-4, shrink=0.5, max_evals=30) -> LineSearchResult:
    """Halve the step until the sufficient-decrease (Armijo) condition holds:
    f(x + ηp) ≤ f(x) + c1·η·∇f(x)ᵀp
    """
    # φ'(0), the slope at the start. Negative for a downhill direction.
    slope = (gx @ p).item()
    # Try the step, and halve it as long as the loss has not decreased enough.
    for n in range(1, max_evals + 1):
        f_new, g_new = f(x + step * p)
        # c1·η·slope is negative, so the loss must drop by at least a small part (c1 = 0.01 %) of what the
        # slope at the start promised. A NaN or infinite loss counts as "step too long".
        if math.isfinite(f_new) and f_new <= fx + c1 * step * slope:
            # 30 halvings make the step about a billion times smaller. If that fails, p is not a usable direction.
            return LineSearchResult(step, f_new, g_new, n, True)
        # Too long: the minimum along p is closer, so try half the distance.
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
    # In words: the first condition refuses steps that are too long (the loss must really go down) and
    # the second one refuses steps that are too short (the slope must have become flatter).
    # c2 = 0.9 is the usual loose value for quasi-Newton methods: the slope only has to lose 10 % of its
    # size, so most of the time the first trial η = 1 is accepted.
    # φ'(0), the slope at the start (negative).
    slope0 = (gx @ p).item()
    # Counter shared by the small functions below (that is what `nonlocal` is for).
    n_evals = 0

    def phi(eta: float) -> tuple[float, float, torch.Tensor, float]:
        """Evaluate one trial step. Returns the tuple (η, φ(η), full gradient, φ'(η))."""
        nonlocal n_evals
        n_evals += 1
        f_eta, g_eta = f(x + eta * p)
        return eta, f_eta, g_eta, (g_eta @ p).item()

    def sufficient_decrease(eta: float, f_eta: float) -> bool:
        """First Wolfe condition. False means that the step is too long."""
        return math.isfinite(f_eta) and f_eta <= fx + c1 * eta * slope0

    def curvature_ok(d_eta: float) -> bool:
        """Second Wolfe condition. slope0 is negative, so -c2·slope0 is positive."""
        return abs(d_eta) <= -c2 * slope0

    def zoom(lo, hi) -> LineSearchResult:
        # lo: point with sufficient decrease and the lowest f found so far; hi: the other end.
        # A trial point is the tuple returned by phi: [0] = η, [1] = loss, [2] = gradient, [3] = slope.
        while n_evals < max_evals:
            # Guess where the minimum is inside the interval.
            eta = _safeguarded_cubic(lo, hi)
            # The interval has become too small to be cut again.
            if eta is None:
                break
            trial = phi(eta)
            _, f_eta, g_eta, d_eta = trial
            # The trial is too high: the good steps lie between lo and the trial, so move the far end in.
            if not sufficient_decrease(eta, f_eta) or f_eta >= lo[1]:
                hi = trial
            else:
                # Low enough and flat enough: both conditions hold, so this step is accepted.
                if curvature_ok(d_eta):
                    return LineSearchResult(eta, f_eta, g_eta, n_evals, True)
                # The trial is the best point so far and becomes the new lo. If the loss increases when we go
                # from the trial towards hi, the minimum is on the other side, between the trial and the old lo.
                if d_eta * (hi[0] - lo[0]) >= 0:
                    hi = lo
                lo = trial
        # No step satisfied both conditions within the budget. Return the best point, marked as failed.
        return LineSearchResult(lo[0], lo[1], lo[2], n_evals, False)

    # ----- Phase 1: start with the first trial and go further until the minimum is surrounded -----
    # `prev` is the previous trial. It starts as the current point (η = 0), which is already known.
    prev = (0.0, fx, gx, slope0)
    eta = step
    # Each pass tries one step. Usually the first one is accepted and the loop runs only once.
    while n_evals < max_evals:
        trial = phi(eta)
        _, f_eta, g_eta, d_eta = trial
        # Case 1, too far: the loss is too high or higher than at the previous trial. The minimum is
        # between the two last trials. (n_evals > 1 skips the comparison on the very first trial.)
        if not sufficient_decrease(eta, f_eta) or (n_evals > 1 and f_eta >= prev[1]):
            return zoom(prev, trial)
        # Case 2, just right: both Wolfe conditions hold.
        if curvature_ok(d_eta):
            return LineSearchResult(eta, f_eta, g_eta, n_evals, True)
        # Case 3, just past the minimum: the loss is low but now goes uphill, so the minimum is behind us.
        if d_eta >= 0:
            return zoom(trial, prev)
        # Case 4, too short: still going steeply downhill, so double the step and try again.
        prev = trial
        eta = min(2 * eta, max_step)
    # The budget is used up without an accepted step.
    return LineSearchResult(prev[0], prev[1], prev[2], n_evals, False)


def _safeguarded_cubic(lo, hi) -> float | None:
    """Minimiser of the cubic through (η, φ, φ') at both ends, kept away from the ends.

    Falls back to bisection when the cubic is unusable. Returns None if the interval has collapsed.
    """
    # We know the loss and the slope at both ends of the interval: four numbers, which is exactly what
    # is needed to draw one cubic curve. Its minimum is a better guess than the middle of the interval.
    # a, b = the two steps; fa, fb = the losses there; da, db = the slopes there.
    a, fa, _, da = lo
    b, fb, _, db = hi
    # lo is the better end, not necessarily the left one, so sort the two ends first.
    left, right = min(a, b), max(a, b)
    width = right - left
    # No room left between the two ends in double precision.
    if width <= 1e-16 * max(1.0, right):
        return None

    # eta stays None as long as the cubic has not given a usable value.
    eta = None
    # The cubic needs four finite numbers (the loss can be infinite after a huge trial step).
    if all(map(math.isfinite, (fa, fb, da, db))):
        # Standard closed formula for the minimiser of the cubic (Nocedal & Wright, equation 3.59).
        d1 = da + db - 3 * (fa - fb) / (a - b)
        disc = d1 * d1 - da * db
        # A negative value means that the cubic has no minimum, so it is not used.
        if disc >= 0:
            # Square root with the sign of (b - a), which picks the minimum and not the maximum of the cubic.
            d2 = math.copysign(math.sqrt(disc), b - a)
            denom = db - da + 2 * d2
            if denom != 0:
                eta = b - (b - a) * (db + d2 - d1) / denom

    # Safeguard: stay at least 10 % away from both ends, so that the interval always shrinks clearly.
    # If the cubic gave nothing or a point too close to an end, take the middle (bisection).
    margin = 0.1 * width
    if eta is None or not math.isfinite(eta) or not (left + margin <= eta <= right - margin):
        eta = 0.5 * (a + b)
    return eta


# Lets a configuration choose the method by name.
LINE_SEARCHES = {"wolfe": strong_wolfe, "armijo": armijo_backtracking, "none": fixed_step}
