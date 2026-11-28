export interface AtomicClaim {
  statement: string;
  supported: boolean;
  reason: string;
}

export interface EvaluationMetrics {
  faithfulness: number;
  answer_relevance: number;
  reasoning: string | null;
  is_abstention: boolean;
  claims: AtomicClaim[];
}

export interface RAGItem {
  id: string;
  question: string;
  contexts: string[];
  answer: string;
  ground_truth: string | null;
  human_faithfulness: number | null;
  metrics: EvaluationMetrics | null;
}

export interface ProportionStat {
  successes: number;
  trials: number;
  estimate: number;
  ci_low: number;
  ci_high: number;
}

export interface FaithfulnessEstimate {
  method: "ppi++" | "judge_only";
  estimate: number;
  ci_low: number;
  ci_high: number;
  n_labeled: number;
  n_unlabeled: number;
  judge_weight: number | null;
}

export interface MeanStat {
  estimate: number;
  ci_low: number;
  ci_high: number;
  n: number;
}

export interface JudgeAudit {
  hallucination_threshold: number;
  precision: ProportionStat | null;
  recall: ProportionStat | null;
  accuracy: ProportionStat | null;
  bias: MeanStat | null;
}

export interface StatisticalReport {
  confidence: number;
  faithfulness: FaithfulnessEstimate | null;
  abstention_rate: ProportionStat | null;
  judge_audit: JudgeAudit | null;
}

export interface AuditDataset {
  total_queries: number;
  avg_faithfulness: number;
  avg_relevance: number;
  items: RAGItem[];
  statistics: StatisticalReport | null;
}

export async function fetchReport(): Promise<AuditDataset> {
  const res = await fetch("/api/report");
  if (!res.ok) {
    if (res.status === 404) {
      throw new Error("No dataset loaded. Run `rag-audit <file>` to evaluate one.");
    }
    throw new Error(`Request failed with status ${res.status}`);
  }
  return res.json();
}
