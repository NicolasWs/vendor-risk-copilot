# Vendor & Risk Decisioning Copilot

**A governed AI agent that recommends, explains, and audits broker /
data-vendor selection decisions for capital-markets trading desks.**

This project is **inspired by a real-world vendor-selection problem; all
data is synthetic.**

## Why this project exists

Trading-ops and compliance committees today choose and re-approve
brokers and market-data vendors largely on spreadsheets and tribal
knowledge. Banks (per Dataiku/Snowflake's 2026 FSI guidance) are moving
this decision into **governed AI agents**: a model scores the vendor,
an agent explains *why* in plain English, and every decision is logged
for audit — no black box, no un-reviewable autonomy.

This repo is a compact, runnable demonstration of that pattern, built
the way a PM should: a one-page PRD first, then the smallest pipeline
that proves the point, then an explainability layer a non-technical
committee can actually read.

## Why this matters (context from the industry)

Broker and market-data vendor selection sits where two cost lines meet: trading commissions and market-data spend. The industry context as of 2025-2026:

- Market data spend keeps climbing. Substantive Research & Expand Research report average renewal increases of **15% in 2024** for major data vendors while budgets grew about **2%** the same year, with some firms paying **up to 12× more than peers** for identical products ([The TRADE, Feb 2025](https://www.thetradenews.com/market-data-prices-officially-reach-unsustainable-levels-new-research-finds/)).
- Firms overspend on market data by an estimated **~30%** because of opaque pricing and weak negotiation leverage ([Sia Partners, Jun 2025](https://www.sia-partners.com/en/insights/publications/rewriting-rules-market-data-management)).
- More than half of asset managers (56%) cite **staying compliant with vendor contracts** as their top market-data administration challenge, and 84% plan to review data services and contracts within 24 months ([Cutter Associates MDA Benchmarking, Oct 2025](https://www.cutterassociates.com/news/cutter-associates-reveals-findings-from-2025-market-data-spend-and-administration-benchmarking-survey)).
- On the research side, the FCA's 2025 "joint payments" reversal is pushing asset managers to re-tender and re-vote brokers: 87% of surveyed firms expect at least half of research budgets to become client-funded within two years ([Substantive Research, Jul 2025](https://substantiveresearch.com/insights-and-press/buy-side-survey-reveals-mifid-ii-reversal-as-europe-moves-back-to-csas/), [Nov 2025](https://substantiveresearch.com/insights-and-press/buy-side-survey-confirms-that-uk-eu-regulators-were-right-to-soften-mifid-ii/)). Every re-tender is a vendor-selection season.
- Regulators are converging on the same requirement for AI in these decisions: the FSB's final report on sound practices for responsible AI adoption (Oct 2025) insists on explainability, human oversight and third-party risk management ([FSB, Oct 2025](https://fsb.org/uploads/P151026-1.pdf)), and BoE/FCA survey work finds 80% of firms already use some form of AI agent but only 2% grant broad autonomy ([BoE/FCA AI in UK Financial Services survey, Oct 2026](https://www.bankofengland.co.uk/report/2026/artificial-intelligence-in-uk-financial-services-2026)).

The pattern this repo demonstrates — a model scores, an agent explains in plain English, everything is logged, a human committee signs off — is exactly the "rationed autonomy" regulators and industry writers describe. This repo's specific contribution is showing the full loop, memo and audit trail included, on data anyone can regenerate.

## What it does

1. **`src/pipeline/generate_data.py`** — synthesizes 1,200 realistic
   vendor/mandate evaluations (cost, latency, fill rate, data quality,
   compliance flags, SLA breaches) with a correlated latent "vendor
   quality" factor, so the signal is learnable but noisy — like real
   vendor data.
2. **`src/pipeline/train_model.py`** — a scikit-learn pipeline
   (StandardScaler + OneHotEncoder + RandomForest) mirroring a Dataiku
   DSS "Quick Prototypes" flow: split → prepare → train → evaluate →
   score. Outputs validation metrics, feature importances, and a fully
   scored dataset.
3. **`src/agent/memo_agent.py`** — the "last mile" most ML projects
   skip. Converts model output into a committee-readable recommendation
   memo per vendor/mandate: APPROVE / DECLINE-ESCALATE, confidence,
   top decision drivers, explicit risk flags, and an audit log
   (`data/agent_audit_log.jsonl`) of every input/output pair —
   the governance pattern enterprise AI buyers are asking for in 2026.
   The memo is rendered by a deterministic template: no LLM and no API
   key are involved. Audit entries are only ever appended while a run is
   in progress; the script entry point (`python src/agent/memo_agent.py`)
   deletes the previous log when it starts, so each demo run begins with
   a fresh file ("append-only" holds *within* a run, not across runs).
4. **`src/eval/run_eval.py`** — a small regression check of the memo
   agent against a 6-case golden set (see the caveat under *Evaluation*).

## Results (demo figures, synthetic data)

These numbers are **demo figures on synthetic data**, not evidence that the
model would predict real vendor decisions. The data generator draws every
metric from a latent "vendor quality" factor and builds the approval label
from those same fields plus noise, so the random forest is largely
re-learning a rule the generator wrote. The figures show that the pipeline
runs end to end; they say nothing about performance on real data.

- 1,200 synthetic rows, 45% approval rate (label threshold set at the
  55th percentile of a synthetic score)
- RandomForest: **87.9% accuracy, 0.965 AUC** on the held-out test set
  (240 rows). Seeds are fixed (1337) for data generation, the split and the
  model; the figures were re-computed from a clean virtualenv with the
  Quickstart below and came out identical (0.8792 / 0.965).
- Top drivers (global feature importance, in the synthetic data):
  compliance flags (31%), data quality score (16%), fill rate (11%),
  cost (11%)
- Sample memo (see `data/sample_memos.json` for all 20):

  > Recommendation: DECLINE / ESCALATE (96% model confidence) for
  > Baskerville Markets on Derivatives mandates, APAC region. Key
  > drivers: compliance_flags_12m = 2; data_quality_score = 65.7;
  > fill_rate = 0.8944. Risk flags: SLA breach rate 9.5% above 8%
  > threshold. This assessment is model-generated from historical
  > vendor performance data and should be reviewed by the trading-ops
  > committee before final sign-off.

## Evaluation (and its limit)

`python src/eval/run_eval.py` scores the memo agent on 6 hand-written cases
and exits non-zero if a regression gate fails. It currently reports 6/6
(100%) on outcome accuracy, tool precision and tool recall. **Read this as a
regression guard, not as a quality result:** the expected answers in the
golden set were written to match the same thresholds the agent applies
(compliance flags > 2, SLA breach rate > 8%, data quality < 60), so the
check is circular. It catches accidental changes to those rules; it does not
show that the rules or the model are right.

## Tests

`pytest -q` runs 3 offline unit tests (no model, no generated data, no LLM
key, no network; nothing is written under `data/`): the three flag
thresholds, the APPROVE vs DECLINE / ESCALATE memo logic, and the
append-only behaviour of the audit log within a run.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/pipeline/generate_data.py   # -> data/vendor_mandates.csv
python src/pipeline/train_model.py     # -> data/scored_mandates.csv, metrics, feature importances, data/model.joblib
python src/agent/memo_agent.py         # -> data/sample_memos.json, audit log
python src/eval/run_eval.py            # -> eval_data/eval_scorecard.json (regression gate)
pytest -q                              # unit tests
```

Run everything from the repository root. `data/model.joblib` is not
committed (it is a binary pickle tied to library versions): `train_model.py`
regenerates it, and `run_eval.py` needs it.

## Product artifacts

- [`docs/PRD.md`](docs/PRD.md) — one-page PRD: problem, users, success
  metrics, v1→v3 roadmap
- `docs/demo.md` — walkthrough script for a 3-minute demo video

## License

MIT — see [`LICENSE`](LICENSE). Copyright (c) 2026 Nicolas Wajs.

## Disclaimer

All vendor names, figures, and performance data in this repository are
**synthetic**, generated by `generate_data.py`. No client, employer, or
real vendor data is used or referenced.
