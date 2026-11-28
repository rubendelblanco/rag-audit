from rag_audit.models import EvaluationMetrics, RAGItem
from rag_audit.stats.report import build_report


def _item(i: int, judge: float, human: float | None = None, abstain: bool = False) -> RAGItem:
    return RAGItem(
        id=str(i),
        question="q",
        contexts=["c"],
        answer="a",
        human_faithfulness=human,
        metrics=EvaluationMetrics(faithfulness=judge, answer_relevance=1.0, is_abstention=abstain),
    )


def test_without_labels_reports_judge_only():
    items = [_item(i, 1.0 if i % 4 else 0.5) for i in range(20)]
    report = build_report(items)
    assert report.faithfulness.method == "judge_only"
    assert report.faithfulness.n_labeled == 0
    assert report.judge_audit is None
    assert report.faithfulness.ci_low <= report.faithfulness.estimate <= report.faithfulness.ci_high


def test_with_labels_uses_ppi_and_audits_judge():
    # Judge says everything is fine; humans found hallucinations in 2 of 6.
    labeled = [_item(i, 1.0, human=0.0 if i < 2 else 1.0) for i in range(6)]
    unlabeled = [_item(100 + i, 1.0) for i in range(30)]
    report = build_report(labeled + unlabeled)

    assert report.faithfulness.method == "ppi++"
    assert report.faithfulness.n_labeled == 6
    assert report.faithfulness.n_unlabeled == 30
    assert report.faithfulness.estimate < 1.0  # judge's optimism corrected

    audit = report.judge_audit
    assert audit.recall.successes == 0 and audit.recall.trials == 2  # missed both
    assert audit.precision is None  # judge never flagged anything
    assert audit.bias.estimate > 0  # too lenient


def test_abstention_rate_and_unscored_items():
    items = [_item(i, 1.0, abstain=i < 3) for i in range(10)]
    items.append(RAGItem(id="x", question="q", contexts=[], answer="a"))
    report = build_report(items)
    assert report.abstention_rate.successes == 3
    assert report.abstention_rate.trials == 10


def test_confidence_bounds_are_clipped():
    items = [_item(i, 1.0, human=1.0) for i in range(5)] + [_item(9, 1.0)]
    f = build_report(items).faithfulness
    assert 0.0 <= f.ci_low <= f.ci_high <= 1.0
