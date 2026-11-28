import { useEffect, useState } from "react";
import { fetchReport, type AuditDataset, type ProportionStat } from "./api";
import { StatCard } from "./components/StatCard";
import { ItemCard } from "./components/ItemCard";
import { scoreLevel } from "./score";

const fmt = (x: number) => x.toFixed(2);
const ci = (low: number, high: number, conf: number) =>
  `${Math.round(conf * 100)}% CI [${fmt(low)}, ${fmt(high)}]`;
const prop = (p: ProportionStat | null) => (p ? fmt(p.estimate) : "—");
const propDetail = (p: ProportionStat | null, conf: number) =>
  p ? `${p.successes}/${p.trials} · ${ci(p.ci_low, p.ci_high, conf)}` : "no cases";

export default function App() {
  const [dataset, setDataset] = useState<AuditDataset | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchReport()
      .then(setDataset)
      .catch((err: Error) => setError(err.message));
  }, []);

  if (error) {
    return (
      <div className="app-shell">
        <div className="empty-state">
          <h1>RAG-Audit</h1>
          <p>{error}</p>
        </div>
      </div>
    );
  }

  if (!dataset) {
    return (
      <div className="app-shell">
        <div className="empty-state">
          <p>Loading report…</p>
        </div>
      </div>
    );
  }

  const stats = dataset.statistics;
  const conf = stats?.confidence ?? 0.95;
  const faith = stats?.faithfulness;
  const audit = stats?.judge_audit;

  return (
    <div className="app-shell">
      <header className="app-header">
        <h1>RAG-Audit</h1>
        <div className="stats-row">
          <StatCard label="Queries" value={String(dataset.total_queries)} />
          {faith ? (
            <StatCard
              label={faith.method === "ppi++" ? "Faithfulness (PPI++)" : "Faithfulness (judge only)"}
              value={fmt(faith.estimate)}
              variant={scoreLevel(faith.estimate)}
              detail={ci(faith.ci_low, faith.ci_high, conf)}
              title={
                faith.method === "ppi++"
                  ? `Judge scores debiased with ${faith.n_labeled} human labels (judge weight λ=${fmt(faith.judge_weight ?? 0)}).`
                  : "No human labels: the interval covers sampling noise only, not the judge's own errors. Add human_faithfulness to a random subset of items to correct for them."
              }
            />
          ) : (
            <StatCard
              label="Avg Faithfulness"
              value={fmt(dataset.avg_faithfulness)}
              variant={scoreLevel(dataset.avg_faithfulness)}
            />
          )}
          <StatCard
            label="Avg Relevance"
            value={fmt(dataset.avg_relevance)}
            variant={scoreLevel(dataset.avg_relevance)}
          />
          {stats?.abstention_rate && (
            <StatCard
              label="Abstention rate"
              value={prop(stats.abstention_rate)}
              detail={propDetail(stats.abstention_rate, conf)}
            />
          )}
        </div>

        {audit && (
          <>
            <h2 className="section-title">Judge audit (vs. human labels)</h2>
            <div className="stats-row">
              <StatCard
                label="Hallucination recall"
                value={prop(audit.recall)}
                detail={propDetail(audit.recall, conf)}
                title="Share of human-confirmed hallucinations the judge caught."
              />
              <StatCard
                label="Hallucination precision"
                value={prop(audit.precision)}
                detail={propDetail(audit.precision, conf)}
                title="Share of judge flags that humans confirmed."
              />
              <StatCard
                label="Agreement"
                value={prop(audit.accuracy)}
                detail={propDetail(audit.accuracy, conf)}
              />
              {audit.bias && (
                <StatCard
                  label="Judge bias (judge − human)"
                  value={(audit.bias.estimate >= 0 ? "+" : "") + fmt(audit.bias.estimate)}
                  detail={ci(audit.bias.ci_low, audit.bias.ci_high, conf)}
                  title="Positive: the judge is more lenient than humans."
                />
              )}
            </div>
          </>
        )}
      </header>

      <main className="item-list">
        {dataset.items.map((item) => (
          <ItemCard key={item.id} item={item} />
        ))}
      </main>
    </div>
  );
}
