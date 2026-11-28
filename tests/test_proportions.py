import math

import pytest

from rag_audit.stats.proportions import binom_cdf, clopper_pearson, proportion


@pytest.mark.parametrize(
    "k, n, expected",
    [
        # Reference values from scipy.stats.binomtest(k, n).proportion_ci("exact")
        (5, 10, (0.187086, 0.812914)),
        (0, 10, (0.0, 0.308497)),
        (10, 10, (0.691503, 1.0)),
        (1, 20, (0.001265, 0.248733)),
    ],
)
def test_clopper_pearson_matches_reference(k, n, expected):
    low, high = clopper_pearson(k, n, 0.95)
    assert low == pytest.approx(expected[0], abs=1e-5)
    assert high == pytest.approx(expected[1], abs=1e-5)


@pytest.mark.parametrize("n", [5, 30, 200])
@pytest.mark.parametrize("p", [0.01, 0.1, 0.5, 0.93])
def test_clopper_pearson_exact_coverage_is_at_least_nominal(n, p):
    intervals = [clopper_pearson(k, n, 0.95) for k in range(n + 1)]
    coverage = sum(
        math.comb(n, k) * p**k * (1 - p) ** (n - k)
        for k, (low, high) in enumerate(intervals)
        if low <= p <= high
    )
    assert coverage >= 0.95 - 1e-9


def test_binom_cdf_edges():
    assert binom_cdf(-1, 10, 0.3) == 0.0
    assert binom_cdf(10, 10, 0.3) == 1.0
    assert binom_cdf(3, 10, 0.5) == pytest.approx(176 / 1024)


def test_large_n_is_stable():
    low, high = clopper_pearson(5000, 10000)
    assert low == pytest.approx(0.4902, abs=1e-3)
    assert high == pytest.approx(0.5098, abs=1e-3)


def test_proportion_empty_is_none():
    assert proportion(0, 0) is None


@pytest.mark.parametrize("k, n", [(-1, 5), (6, 5), (0, 0)])
def test_invalid_inputs(k, n):
    with pytest.raises(ValueError):
        clopper_pearson(k, n)
