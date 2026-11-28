interface StatCardProps {
  label: string;
  value: string;
  variant?: "good" | "warn" | "bad" | "neutral";
  detail?: string;
  title?: string;
}

export function StatCard({ label, value, variant = "neutral", detail, title }: StatCardProps) {
  return (
    <div className={`stat-card stat-${variant}`} title={title}>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {detail && <div className="stat-detail">{detail}</div>}
    </div>
  );
}
