# rag-audit

**Local RAG evaluation whose numbers come with statistical guarantees.**

Most RAG evaluation tools ask an LLM judge to score your answers and report the
average. That number has two problems nobody shows you:

1. **The judge is wrong some of the time, in a biased way.** A lenient judge
   reports 0.85 faithfulness when the truth is 0.70, and averaging over more
   items only makes it more confidently wrong.
2. **There is no uncertainty.** A mean over 20 questions is displayed exactly
   like a mean over 2 000.

rag-audit runs the usual claim-level LLM evaluation locally. If you also
hand-label a small **random** subset of answers, it uses
**prediction-powered inference (PPI++)** to correct the judge's bias, and reports
faithfulness as an estimate with a **valid confidence interval**. It also
audits the judge itself: how many hallucinations it catches, how many of its
flags are real, and how lenient it is, each with an exact interval.

```
# 300 answers, 60 hand-labelled (synthetic demo, true faithfulness 0.70)
Faithfulness (PPI++)   0.69   95% CI [0.60, 0.78]
Judge bias             +0.14  95% CI [0.06, 0.23]    → the judge is too lenient
Hallucination recall   0.73   11/15 · 95% CI [0.45, 0.92]
```

---

## Contents

- [Quickstart](#quickstart)
- [Input format](#input-format)
- [How the evaluation works](#how-the-evaluation-works)
- [Theory](#theory)
  - [PPI++: debiasing the judge](#ppi-debiasing-the-judge)
  - [Exact intervals for the judge audit](#exact-intervals-for-the-judge-audit)
  - [Assumptions](#assumptions)
- [Simulation](#simulation)
- [Development](#development)
- [Roadmap](#roadmap)
- [References](#references)

## Quickstart

Requirements: Python ≥ 3.10, [uv](https://docs.astral.sh/uv/), Node 20 (to build
the dashboard) and [Ollama](https://ollama.com/) with a local model.

```bash
git clone https://github.com/rubendelblanco/rag-audit.git
cd rag-audit

# Build the dashboard (bundled into the Python package)
cd frontend && npm ci && npm run build && cd ..

uv sync
ollama pull llama3.2

uv run rag-audit my_rag_outputs.json --model ollama/llama3.2
```

The CLI evaluates every item, prints a summary and opens the dashboard at
`http://127.0.0.1:8844`.

| Option | Default | |
|---|---|---|
| `--model`, `-m` | `ollama/llama3.2` | Judge, as `provider/model` |
| `--confidence`, `-c` | `0.95` | Confidence level for every interval |
| `--port`, `-p` | `8844` | Dashboard port |
| `--no-browser` | off | Don't open the browser |

## Input format

A JSON array of RAG outputs:

```json
[
  {
    "id": "q-001",
    "question": "When did the Golden Gate Bridge open?",
    "contexts": ["The Golden Gate Bridge opened to traffic on May 27, 1937."],
    "answer": "It opened in 1937 and its towers are 227 m tall.",
    "ground_truth": "1937",
    "human_faithfulness": 0.5
  }
]
```

| Field | Required | Meaning |
|---|---|---|
| `id`, `question`, `contexts`, `answer` | yes | One RAG interaction |
| `ground_truth` | no | Reference answer (not used for faithfulness) |
| `human_faithfulness` | no | Your own score in [0, 1]: 0/1, or fraction of supported claims |
| `metrics` | no | Precomputed judge output; items that have it are not re-evaluated |

**Labelling protocol.** Pick the items to label **uniformly at random** (for
example, shuffle the file and label the first *n*). With no labels, rag-audit
still works but marks the estimate `judge only` and its interval covers only
sampling noise, not the judge's errors. In the simulation below, *n* ≈ 50–100
labels was enough for intervals that are both valid and tight.

## How the evaluation works

Each answer goes through a claim-level pipeline
([`evaluators/base.py`](src/rag_audit/evaluators/base.py)):

1. **Extract** the atomic factual claims from the answer, and from the answer
   only, so the extractor cannot pull facts from the context or the reference.
   Honest abstentions ("the context doesn't say") are detected here.
2. **Verify** each claim against the retrieved contexts, one call per claim,
   reasoning first and verdict second.
3. **Score relevance** of the answer to the question, independently.

Faithfulness for one item is computed deterministically:

```math
f = \frac{\#\{\text{supported claims}\}}{\#\{\text{claims}\}}, \qquad f = 1 \text{ for an abstention.}
```

The LLM never outputs this number directly. LLMs classify one claim at a time
reasonably well, but they are poor at producing calibrated floats. Because
abstentions count as faithful, the **abstention rate** is reported separately so
that a RAG which refuses everything cannot look perfect.

## Theory

### PPI++: debiasing the judge

Let $Y \in [0,1]$ be the human faithfulness of an answer and $f \in [0,1]$ the
judge's score. We want $\theta = \mathbb{E}[Y]$. We have $n$ items with both
$(Y_i, f_i)$ and $N$ items with only $\tilde f_j$, typically $N \gg n$.

* **Judge only:** $\bar f$ estimates $\mathbb{E}[f]$, not $\theta$. Its interval
  shrinks like $1/\sqrt{N}$ around the wrong value.
* **Human only:** $\bar Y$ is unbiased, but its interval shrinks like $1/\sqrt{n}$,
  and labels are expensive.

PPI combines both. For any fixed $\lambda$,

```math
\hat\theta_\lambda \;=\; \underbrace{\frac{1}{n}\sum_{i=1}^{n}\bigl(Y_i - \lambda f_i\bigr)}_{\text{labelled: measures the bias}} \;+\; \underbrace{\lambda\,\frac{1}{N}\sum_{j=1}^{N}\tilde f_j}_{\text{unlabelled: low variance}}
```

is **unbiased** for $\theta$, because
$\mathbb{E}[\hat\theta_\lambda] = \mathbb{E}[Y] - \lambda\mathbb{E}[f] + \lambda\mathbb{E}[f] = \theta$,
whatever the judge does. Since the two samples are independent,

```math
\operatorname{Var}(\hat\theta_\lambda) \;=\; \frac{\operatorname{Var}(Y - \lambda f)}{n} \;+\; \lambda^2\,\frac{\operatorname{Var}(f)}{N}.
```

Setting the derivative with respect to $\lambda$ to zero gives the
variance-minimising weight (PPI++):

```math
\lambda^\star \;=\; \frac{\operatorname{Cov}(Y, f)}{\left(1 + \frac{n}{N}\right)\operatorname{Var}(f)}.
```

* $\lambda = 0$ is the human-only estimator, and $\lambda = 1$ is the original PPI.
* A judge uncorrelated with humans gets $\lambda^\star \approx 0$, so a useless
  judge degrades gracefully to the human-only interval instead of making it
  wider.
* rag-audit estimates $\lambda^\star$ from the labelled sample and clips it to
  $[0, 1]$.

The reported interval is the CLT interval with plug-in variances,

```math
\hat\theta_{\hat\lambda} \;\pm\; z_{1-\alpha/2}\sqrt{\frac{\widehat{\operatorname{Var}}(Y - \hat\lambda f)}{n} + \hat\lambda^2\frac{\widehat{\operatorname{Var}}(\tilde f)}{N}},
```

clipped to $[0, 1]$. Clipping cannot reduce coverage, since $\theta \in [0,1]$.

Compared with human-only, the gain is
$\operatorname{Var}(\hat\theta_{\lambda^\star}) / \operatorname{Var}(\bar Y) \approx 1 - \rho^2$
when $N \gg n$, where $\rho$ is the human–judge correlation. A judge with
$\rho = 0.7$ is worth roughly doubling the number of human labels.

Implementation: [`stats/ppi.py`](src/rag_audit/stats/ppi.py).

### Exact intervals for the judge audit

On the labelled items, an answer counts as hallucinated when its score is below
a threshold (default 1.0: at least one unsupported claim). Comparing the
judge's flags with the humans' gives:

| Metric | Successes / trials |
|---|---|
| Recall | hallucinations the judge caught / human-confirmed hallucinations |
| Precision | judge flags confirmed by humans / judge flags |
| Agreement | items where judge and human agree / labelled items |
| Bias | mean of $f_i - Y_i$, with a CLT interval; $> 0$ means a lenient judge |

These are proportions over small samples, often with $p$ near 0 or 1. In that
regime the normal (Wald) interval badly under-covers, so rag-audit uses the
**Clopper–Pearson** interval, which inverts two exact binomial tests:

```math
p_L:\; \Pr_{p_L}(X \ge k) = \tfrac{\alpha}{2}, \qquad
p_U:\; \Pr_{p_U}(X \le k) = \tfrac{\alpha}{2}, \qquad X \sim \operatorname{Bin}(n, p).
```

Its coverage is $\ge 1-\alpha$ for every $p$ and every $n$, so it is
conservative by construction. The bounds are found by bisection on the exact
binomial CDF, evaluated in log-space. The implementation is pure Python with no
SciPy ([`stats/proportions.py`](src/rag_audit/stats/proportions.py)). The tests
check its exact coverage, computed by summing the binomial pmf, and compare it
against SciPy reference values.

### Assumptions

* **Random labelling.** The labelled items must be a uniform random sample of
  the same distribution as the rest. Labelling only the "suspicious" answers
  breaks the unbiasedness argument above.
* **The intervals are asymptotic.** The PPI interval relies on the CLT. With
  very few labels it under-covers; see $n = 20$ below.
* **Human labels are the ground truth.** PPI corrects the judge towards *your*
  labels. Inconsistent labellers produce a valid interval around an
  inconsistent target.

## Simulation

[`benchmarks/coverage.py`](benchmarks/coverage.py) draws a population where the
true faithfulness rate is 0.70. Its judge is realistically lenient: it misses
30 % of hallucinations and raises false alarms on 5 % of faithful answers, so
$\mathbb{E}[f] = 0.755$. Each repetition draws $n$ labelled and $N = 2000$
judge-only items and builds three 95 % intervals for $\theta$:

```bash
uv run python benchmarks/coverage.py   # 1000 reps per row, seed 0
```

| human labels *n* | method | coverage | mean CI width |
|---:|---|---:|---:|
| 20 | judge only | 0.0 % | 0.038 |
| 20 | human only | 93.9 % | 0.399 |
| 20 | **PPI++** | 86.1 % | 0.270 |
| 50 | judge only | 0.0 % | 0.037 |
| 50 | human only | 92.7 % | 0.254 |
| 50 | **PPI++** | **93.0 %** | **0.180** |
| 100 | judge only | 0.0 % | 0.037 |
| 100 | human only | 94.9 % | 0.179 |
| 100 | **PPI++** | **94.2 %** | **0.130** |
| 200 | judge only | 0.0 % | 0.036 |
| 200 | human only | 94.3 % | 0.127 |
| 200 | **PPI++** | **94.6 %** | **0.095** |

What this shows:

* **Trusting the judge is confidently wrong.** Its interval is the narrowest of
  the three and never contains the truth, because it is centred on 0.755.
* **PPI++ restores nominal coverage** from $n \approx 50$, with intervals about
  **25–29 % narrower** than human-only. Squaring the width ratio, that is
  equivalent to **1.8–2× more human labels** for free.
* **At $n = 20$, PPI++ under-covers (86 %).** With so few labels,
  $\hat\lambda$ and the variances are estimated from the same tiny sample, and
  the CLT has not kicked in yet. Use at least ~50 labels. A small-sample fix
  is on the roadmap.

A smaller version of this simulation ($n = 80$, $N = 1000$, 400 reps) runs as
a test in `tests/test_ppi.py`, so a regression in the estimator fails CI.

## Development

```bash
uv sync
uv run pytest                 # unit tests + coverage simulation
cd frontend && npm run dev    # dashboard with hot reload, proxied to :8844
```

```
src/rag_audit/
├── cli.py              # Typer CLI: load, evaluate, serve
├── server.py           # FastAPI: /api/report + static dashboard
├── models.py           # Pydantic models (items, metrics, statistical report)
├── evaluators/         # Pluggable judges (provider/model); Ollama for now
└── stats/
    ├── proportions.py  # Exact binomial CDF, Clopper–Pearson
    ├── ppi.py          # PPI++ mean estimation
    └── report.py       # Items → StatisticalReport
frontend/               # React + Vite dashboard
benchmarks/coverage.py  # Monte Carlo coverage study
```

New judge providers implement a single `chat_json(system, user, schema)`
function. See [`evaluators/__init__.py`](src/rag_audit/evaluators/__init__.py).

## Roadmap

- [x] Claim-level faithfulness with a local judge
- [x] PPI++ faithfulness intervals and judge audit
- [ ] Small-sample PPI (cross-fitted $\lambda$, $t$-quantiles) to fix $n < 50$
- [ ] Continuous judge scores (logprobs or self-consistency) instead of binary verdicts
- [ ] **Conformal risk control**: calibrate an alert threshold with the guarantee
      "among accepted answers, at most $\alpha$ hallucinate, with probability $\ge 1-\delta$"
- [ ] More judge providers (OpenAI, Anthropic)
- [ ] `pip install` without building the frontend first

## References

- A. N. Angelopoulos, S. Bates, C. Fannjiang, M. I. Jordan, T. Zrnic.
  *Prediction-Powered Inference.* Science, 2023.
- A. N. Angelopoulos, J. C. Duchi, T. Zrnic.
  *PPI++: Efficient Prediction-Powered Inference.* arXiv:2311.01453, 2023.
- C. J. Clopper, E. S. Pearson. *The use of confidence or fiducial limits
  illustrated in the case of the binomial.* Biometrika, 1934.
- S. Es, J. James, L. Espinosa-Anke, S. Schockaert.
  *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* 2023.
