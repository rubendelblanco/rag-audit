"""Turn evaluated items into a StatisticalReport (the API/dashboard view)."""

from typing import Sequence

from rag_audit.models import (
    FaithfulnessEstimate,
    JudgeAudit,
    MeanStat,
    ProportionStat,
    RAGItem,
    StatisticalReport,
)
from rag_audit.stats.ppi import classical_mean, ppi_mean
from rag_audit.stats.proportions import Proportion, proportion


def _clip(x: float) -> float:
    # The true mean of a [0, 1] score lies in [0, 1], so clipping the CI
    # never lowers its coverage.
    return min(1.0, max(0.0, x))


def _to_model(p: Proportion | None) -> ProportionStat | None:
    if p is None:
        return None
    return ProportionStat(
        successes=p.successes,
        trials=p.trials,
        estimate=p.estimate,
        ci_low=p.ci_low,
        ci_high=p.ci_high,
    )


def _faithfulness(
    judge_unlabeled: list[float], judge_labeled: list[float], human: list[float], confidence: float
) -> FaithfulnessEstimate | None:
    if len(human) >= 2:
        est = ppi_mean(human, judge_labeled, judge_unlabeled, confidence)
        method = "ppi++"
    else:
        all_judge = judge_unlabeled + judge_labeled
        if len(all_judge) < 2:
            return None
        est = classical_mean(all_judge, confidence)
        method = "judge_only"
    return FaithfulnessEstimate(
        method=method,
        estimate=_clip(est.estimate),
        ci_low=_clip(est.ci_low),
        ci_high=_clip(est.ci_high),
        n_labeled=len(human),
        n_unlabeled=len(judge_unlabeled) if method == "ppi++" else 0,
        judge_weight=est.lam if method == "ppi++" else None,
    )


def _judge_audit(
    judge: list[float], human: list[float], threshold: float, confidence: float
) -> JudgeAudit | None:
    if not human:
        return None
    judge_flag = [f < threshold for f in judge]
    human_flag = [y < threshold for y in human]
    tp = sum(j and h for j, h in zip(judge_flag, human_flag))
    agree = sum(j == h for j, h in zip(judge_flag, human_flag))

    bias = None
    if len(human) >= 2:
        b = classical_mean([f - y for f, y in zip(judge, human)], confidence)
        bias = MeanStat(estimate=b.estimate, ci_low=b.ci_low, ci_high=b.ci_high, n=len(human))

    return JudgeAudit(
        hallucination_threshold=threshold,
        precision=_to_model(proportion(tp, sum(judge_flag), confidence)),
        recall=_to_model(proportion(tp, sum(human_flag), confidence)),
        accuracy=_to_model(proportion(agree, len(human), confidence)),
        bias=bias,
    )


def build_report(
    items: Sequence[RAGItem], confidence: float = 0.95, hallucination_threshold: float = 1.0
) -> StatisticalReport:
    """Statistics over evaluated items; items without metrics are ignored.

    `hallucination_threshold`: an item counts as hallucinated when its
    faithfulness is below it (1.0 = at least one unsupported claim).
    """
    scored = [it for it in items if it.metrics is not None]
    labeled = [it for it in scored if it.human_faithfulness is not None]
    unlabeled = [it for it in scored if it.human_faithfulness is None]

    judge_labeled = [it.metrics.faithfulness for it in labeled]
    human = [it.human_faithfulness for it in labeled]
    judge_unlabeled = [it.metrics.faithfulness for it in unlabeled]

    abstentions = sum(it.metrics.is_abstention for it in scored)

    return StatisticalReport(
        confidence=confidence,
        faithfulness=_faithfulness(judge_unlabeled, judge_labeled, human, confidence),
        abstention_rate=_to_model(proportion(abstentions, len(scored), confidence)),
        judge_audit=_judge_audit(judge_labeled, human, hallucination_threshold, confidence),
    )
