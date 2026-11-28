"""Monte Carlo check of interval coverage under a biased LLM judge.

Reproduces the table in the README:

    uv run python benchmarks/coverage.py

Population: each answer is truly faithful (Y = 1) with probability 0.70.
The judge is lenient: it misses 30% of real hallucinations and flags 5% of
faithful answers, so E[f] = 0.755 while E[Y] = 0.70. For each repetition we
draw n human-labelled items and N judge-only items and build three 95%
intervals for E[Y]:

- judge only: CLT interval on all judge scores (what most tools report)
- human only: CLT interval on the n human labels
- PPI++:      rag-audit's estimator
"""

import argparse
import random
from statistics import fmean

from rag_audit.stats.ppi import classical_mean, ppi_mean

TRUE_P = 0.70
MISS_RATE = 0.30  # P(judge says faithful | hallucination)
FALSE_ALARM = 0.05  # P(judge says hallucination | faithful)


def draw(rng: random.Random, size: int) -> tuple[list[float], list[float]]:
    ys, fs = [], []
    for _ in range(size):
        y = rng.random() < TRUE_P
        f = (rng.random() >= FALSE_ALARM) if y else (rng.random() < MISS_RATE)
        ys.append(float(y))
        fs.append(float(f))
    return ys, fs


def run(n: int, big_n: int, reps: int, confidence: float, rng: random.Random) -> dict:
    hits = {"judge only": 0, "human only": 0, "PPI++": 0}
    widths = {k: [] for k in hits}
    for _ in range(reps):
        y_lab, f_lab = draw(rng, n)
        _, f_unl = draw(rng, big_n)
        estimates = {
            "judge only": classical_mean(f_lab + f_unl, confidence),
            "human only": classical_mean(y_lab, confidence),
            "PPI++": ppi_mean(y_lab, f_lab, f_unl, confidence),
        }
        for name, est in estimates.items():
            hits[name] += est.ci_low <= TRUE_P <= est.ci_high
            widths[name].append(est.ci_high - est.ci_low)
    return {name: (hits[name] / reps, fmean(widths[name])) for name in hits}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=int, nargs="+", default=[20, 50, 100, 200])
    parser.add_argument("--unlabeled", type=int, default=2000)
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    print(
        f"N = {args.unlabeled} judge-only items, {args.reps} reps, "
        f"nominal coverage {args.confidence:.0%}\n"
    )
    print("| human labels n | method | coverage | mean CI width |")
    print("|---:|---|---:|---:|")
    for n in args.labels:
        results = run(n, args.unlabeled, args.reps, args.confidence, rng)
        for name, (coverage, width) in results.items():
            print(f"| {n} | {name} | {coverage:.1%} | {width:.3f} |")


if __name__ == "__main__":
    main()
