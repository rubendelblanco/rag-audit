from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class AtomicClaim(BaseModel):
    """A single, indivisible factual claim extracted from an answer."""

    statement: str
    supported: bool
    reason: str = ""


class EvaluationMetrics(BaseModel):
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevance: float = Field(..., ge=0.0, le=1.0)
    reasoning: Optional[str] = None
    is_abstention: bool = False
    claims: List[AtomicClaim] = Field(default_factory=list)


class RAGItem(BaseModel):
    id: str
    question: str
    contexts: List[str]
    answer: str
    ground_truth: Optional[str] = None
    # Faithfulness as judged by a human (0-1, e.g. 0/1 or fraction of
    # supported claims). Label a uniformly random subset of items: it is
    # what lets the report correct the LLM judge's bias.
    human_faithfulness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    metrics: Optional[EvaluationMetrics] = None


class ProportionStat(BaseModel):
    successes: int
    trials: int
    estimate: float
    ci_low: float
    ci_high: float


class FaithfulnessEstimate(BaseModel):
    # ppi++: judge scores debiased with human labels (valid CI).
    # judge_only: no human labels; the CI covers sampling noise only, not
    # the judge's own errors.
    method: Literal["ppi++", "judge_only"]
    estimate: float
    ci_low: float
    ci_high: float
    n_labeled: int
    n_unlabeled: int
    judge_weight: Optional[float] = None


class MeanStat(BaseModel):
    estimate: float
    ci_low: float
    ci_high: float
    n: int


class JudgeAudit(BaseModel):
    """How well the LLM judge agrees with human labels, on the labelled items."""

    hallucination_threshold: float
    # "Positive" = item flagged as containing a hallucination (score < threshold).
    precision: Optional[ProportionStat] = None
    recall: Optional[ProportionStat] = None
    accuracy: Optional[ProportionStat] = None
    # mean(judge - human): > 0 means the judge is too lenient.
    bias: Optional[MeanStat] = None


class StatisticalReport(BaseModel):
    confidence: float
    faithfulness: Optional[FaithfulnessEstimate] = None
    abstention_rate: Optional[ProportionStat] = None
    judge_audit: Optional[JudgeAudit] = None


class AuditDataset(BaseModel):
    total_queries: int
    avg_faithfulness: float
    avg_relevance: float
    items: List[RAGItem]
    statistics: Optional[StatisticalReport] = None