import random
from statistics import fmean

import pytest

from rag_audit.stats.ppi import classical_mean, ppi_mean

TRUE_P = 0.7  # true (human) hallucination-free rate


def _draw(rng: random.Random, size: int) -> tuple[list[float], list[float]]:
    """Human labels Y and a biased, lenient judge f.

    The judge misses 30% of real hallucinations and flags 5% of correct
    answers, so E[f] = 0.7*0.95 + 0.3*0.3 = 0.755 != E[Y] = 0.7.
    """
    ys, fs = [], []
    for _ in range(size):
        y = 1.0 if rng.random() < TRUE_P else 0.0
        if y == 1.0:
            f = 0.0 if rng.random() < 0.05 else 1.0
        else:
            f = 1.0 if rng.random() < 0.3 else 0.0
        ys.append(y)
        fs.append(f)
    return ys, fs


def _simulate(reps: int = 400, n: int = 80, big_n: int = 1000, seed: int = 0):
    rng = random.Random(seed)
    ppi_hits = judge_hits = 0
    ppi_widths, classical_widths = [], []
    for _ in range(reps):
        y_lab, f_lab = _draw(rng, n)
        _, f_unl = _draw(rng, big_n)
        ppi = ppi_mean(y_lab, f_lab, f_unl)
        naive = classical_mean(f_lab + f_unl)  # trusting the judge blindly
        classical = classical_mean(y_lab)
        ppi_hits += ppi.ci_low <= TRUE_P <= ppi.ci_high
        judge_hits += naive.ci_low <= TRUE_P <= naive.ci_high
        ppi_widths.append(ppi.ci_high - ppi.ci_low)
        classical_widths.append(classical.ci_high - classical.ci_low)
    return ppi_hits / reps, judge_hits / reps, fmean(ppi_widths), fmean(classical_widths)


def test_ppi_covers_true_mean_despite_biased_judge():
    ppi_cov, judge_cov, _, _ = _simulate()
    assert 0.92 <= ppi_cov <= 0.98
    # Taking the judge at face value is confidently wrong.
    assert judge_cov < 0.2


def test_ppi_is_tighter_than_human_labels_alone():
    _, _, ppi_width, classical_width = _simulate()
    assert ppi_width < 0.8 * classical_width


def test_useless_judge_falls_back_to_classical():
    rng = random.Random(1)
    y = [float(rng.random() < 0.5) for _ in range(100)]
    f_lab = [rng.random() for _ in range(100)]  # independent of y
    f_unl = [rng.random() for _ in range(1000)]
    ppi = ppi_mean(y, f_lab, f_unl)
    classical = classical_mean(y)
    assert ppi.lam < 0.2
    assert ppi.ci_high - ppi.ci_low <= 1.05 * (classical.ci_high - classical.ci_low)


def test_fixed_lambda_zero_equals_classical():
    y, f = [1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]
    ppi = ppi_mean(y, f, [1.0, 0.0, 1.0], lam=0.0)
    classical = classical_mean(y)
    assert ppi.estimate == pytest.approx(classical.estimate)
    assert ppi.ci_low == pytest.approx(classical.ci_low)


def test_too_few_labels_raises():
    with pytest.raises(ValueError):
        ppi_mean([1.0], [1.0], [1.0, 0.0])
