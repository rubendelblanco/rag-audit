"""Exact confidence intervals for binomial proportions.

Pure Python (no SciPy): the Clopper-Pearson bounds are found by bisection on
the exact binomial CDF, computed in log-space so it stays stable for large n.
"""

import math
from dataclasses import dataclass

_BISECTION_STEPS = 100  # 2**-100 is far below float resolution


def _log_pmf(i: int, n: int, p: float) -> float:
    log_comb = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
    return log_comb + i * math.log(p) + (n - i) * math.log1p(-p)


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    terms = [_log_pmf(i, n, p) for i in range(k + 1)]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


def _bisect(fn, target: float, increasing: bool) -> float:
    """Find p in [0, 1] with fn(p) == target, for monotone fn."""
    lo, hi = 0.0, 1.0
    for _ in range(_BISECTION_STEPS):
        mid = (lo + hi) / 2
        below = fn(mid) < target
        if below == increasing:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (conservative) two-sided interval for a proportion of k successes in n trials.

    Coverage is guaranteed to be >= `confidence` for every true p, unlike
    the normal (Wald) approximation, which badly under-covers for small n or
    p near 0/1 — exactly the regime of a small hand-labelled audit set.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be between 0 and n")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")

    alpha = 1 - confidence
    # Lower bound: P(X >= k; p) = alpha/2, i.e. 1 - cdf(k-1; p), increasing in p.
    lower = 0.0 if k == 0 else _bisect(lambda p: 1 - binom_cdf(k - 1, n, p), alpha / 2, True)
    # Upper bound: P(X <= k; p) = alpha/2, decreasing in p.
    upper = 1.0 if k == n else _bisect(lambda p: binom_cdf(k, n, p), alpha / 2, False)
    return lower, upper


@dataclass(frozen=True)
class Proportion:
    successes: int
    trials: int
    estimate: float
    ci_low: float
    ci_high: float


def proportion(k: int, n: int, confidence: float = 0.95) -> Proportion | None:
    """k/n with its Clopper-Pearson interval, or None when there are no trials."""
    if n == 0:
        return None
    low, high = clopper_pearson(k, n, confidence)
    return Proportion(successes=k, trials=n, estimate=k / n, ci_low=low, ci_high=high)
