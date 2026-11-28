"""Prediction-powered inference (PPI++) for the mean of a metric.

Setting: an LLM judge scores every item, but the judge is biased in an
unknown way. A small random subset of items also has a human label. PPI
combines both to estimate the *human* mean with a valid confidence interval:

    theta_hat = mean_n(Y - lam * f) + lam * mean_N(f)

where (Y, f) are human label and judge score on the n labelled items and
f on the N unlabelled ones. For any fixed lam this is unbiased for E[Y]:
the labelled term measures (and removes) the judge's bias, while the
unlabelled term borrows its low variance. lam = 0 is the classical estimate
(humans only); lam = 1 is the original PPI. PPI++ (Angelopoulos et al.,
2023, "PPI++: Efficient Prediction-Powered Inference") picks the lam that
minimises the variance:

    lam* = Cov(Y, f) / ((1 + n/N) * Var(f))

so a useless judge degrades gracefully to the classical interval instead of
widening it. The CI is the CLT interval with the plug-in variance

    Var(theta_hat) = Var(Y - lam f) / n + lam^2 Var(f_unlabelled) / N.

Assumption: labelled items are a uniformly random sample of the dataset
(i.i.d. with the unlabelled ones). Hand-picking "interesting" items to label
breaks the guarantee.
"""

from dataclasses import dataclass
from statistics import NormalDist, fmean
from typing import Sequence


def _var(xs: Sequence[float]) -> float:
    """Unbiased sample variance."""
    m = fmean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _cov(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx, my = fmean(xs), fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (len(xs) - 1)


def _z(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    return NormalDist().inv_cdf(0.5 + confidence / 2)


@dataclass(frozen=True)
class MeanEstimate:
    method: str  # "ppi++" or "classical"
    estimate: float
    ci_low: float
    ci_high: float
    confidence: float
    n_labeled: int
    n_unlabeled: int
    lam: float  # weight given to the judge; 0 means it was ignored


def classical_mean(y: Sequence[float], confidence: float = 0.95) -> MeanEstimate:
    """CLT interval using human labels only."""
    if len(y) < 2:
        raise ValueError("need at least 2 labelled items")
    est = fmean(y)
    half = _z(confidence) * (_var(y) / len(y)) ** 0.5
    return MeanEstimate("classical", est, est - half, est + half, confidence, len(y), 0, 0.0)


def ppi_mean(
    y_labeled: Sequence[float],
    f_labeled: Sequence[float],
    f_unlabeled: Sequence[float],
    confidence: float = 0.95,
    lam: float | None = None,
) -> MeanEstimate:
    """PPI++ estimate of E[Y]. Pass `lam` to fix the judge weight instead of tuning it."""
    n, big_n = len(y_labeled), len(f_unlabeled)
    if n != len(f_labeled):
        raise ValueError("y_labeled and f_labeled must have the same length")
    if n < 2:
        raise ValueError("need at least 2 labelled items")
    if big_n < 2:
        return classical_mean(y_labeled, confidence)

    if lam is None:
        var_f = _var(f_labeled)
        lam = 0.0 if var_f == 0 else _cov(y_labeled, f_labeled) / ((1 + n / big_n) * var_f)
        # Outside [0, 1] the tuned weight is usually just noise from a small n.
        lam = min(1.0, max(0.0, lam))

    rectifier = [y - lam * f for y, f in zip(y_labeled, f_labeled)]
    est = fmean(rectifier) + lam * fmean(f_unlabeled)
    variance = _var(rectifier) / n + lam**2 * _var(f_unlabeled) / big_n
    half = _z(confidence) * variance**0.5
    return MeanEstimate("ppi++", est, est - half, est + half, confidence, n, big_n, lam)
