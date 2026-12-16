# OpsPilot

**Sends each support ticket to the right queue, and hands the unclear ones to a person.**

![OpsPilot: 3,563 test tickets as dots. 1,896 sure and right, 336 sure but wrong, 1,331 unsure and passed to a person](docs/cover.svg)

[Model on Hugging Face](https://huggingface.co/shubhamjoshipro/opspilot-routing-modernbert-base-clean-v1) · [How the routing works](#what-the-routing-layer-actually-does) · [Known limitations](#known-limitations) · [Run it](#running-it)

- **74.0% accurate** on 3,563 tickets the model had never seen. Always picking the biggest queue gets 59.5%.
- **At a 0.80 confidence cutoff** it routes 62.5% of tickets on its own and gets 85.0% of those right. The rest go to a person.
- **The labels mattered as much as the model.** Accuracy stalled at 52.3% with ten overlapping categories. Merging them into seven real queues helped most, partly because that is an easier problem.

The classifier is a fine-tuned ModernBERT, trained on public tickets. Plain rules sit on top of it: a ticket that mentions a lawsuit goes to a person however sure the model is.

---

## Results

Ticket routing from `subject + body`, fixed splits, `random_state=42`.

| Model | Taxonomy | Split | Accuracy | Macro-F1 | Weighted-F1 | Trained on |
|---|---|---|---:|---:|---:|---|
| TF-IDF + Logistic Regression | 10-class | test | 0.4409 | 0.4121 | 0.4430 | 16,622 |
| ModernBERT-base | 10-class | unrecorded | 0.5229 | 0.4725 | 0.5158 | 16,622 |
| **ModernBERT-base + `clean_v1`** | **7-class** | **validation** | **0.7313** | 0.5630 | **0.7127** | 16,622 |
| Jev (TypeSafe System One) | 7-class | validation | 0.5458 | 0.3289 | 0.5552 | **0 — zero-shot** |
| *Majority-class baseline* | *7-class* | *validation* | *0.5946* | *—* | *—* | *—* |

Re-running the published checkpoint locally on the same split reproduces
`0.7294` against the recorded `0.7313`, a 0.2pp difference attributable to
tokenizer and batching details. Both systems have been run row-by-row, so the
comparison is paired: ModernBERT is exclusively correct on 883 tickets, Jev on
229 (McNemar p = 5.5e-91). The gap is not sampling noise.

### Final held-out evaluation

Development and model selection happened on validation. The test split was
touched once, at the end, and these numbers are locked. 95% CIs are percentile
bootstrap over 2,000 ticket resamples.

| Metric | Test (n=3,563) | 95% CI |
|---|---:|---|
| Accuracy | **0.7398** | [0.7258, 0.7544] |
| Macro-F1 | 0.5759 | [0.5465, 0.6034] |
| Weighted-F1 | 0.7208 | [0.7053, 0.7374] |
| ECE | 0.0803 | — |
| Majority baseline | 0.5947 | — |
| Latency p50 / p95 | 56.7ms / 84.4ms | — |

Test accuracy (0.7398) exceeds validation (0.7294), so the development process
did not overfit the validation set. The lift over the majority baseline is
+0.1451 and the CI lower bound clears it, so the model is doing real work —
but see the per-class table below before reading 74% as "good".

| Queue | Precision | Recall | Support |
|---|---:|---:|---:|
| technical_product_support | 0.7640 | **0.9136** | 2,119 |
| billing_and_payments | 0.8408 | 0.7273 | 363 |
| service_outages_and_maintenance | 0.7850 | 0.5957 | 141 |
| customer_general | 0.5809 | 0.4037 | 587 |
| sales_and_pre_sales | 0.5970 | 0.3704 | 108 |
| returns_and_exchanges | 0.5294 | 0.3068 | 176 |
| human_resources | 0.6774 | 0.3043 | 69 |

Macro recall is 0.5174 against macro precision of 0.6821. The model
systematically under-predicts minority queues and over-predicts the majority
one — a textbook class-imbalance signature, and the clearest improvement
target. `train_modernbert.py` already exposes `--class-weighting
sqrt_balanced`; the published run used `none`.

### Confidence gating

Coverage and accuracy on auto-routed tickets, test split:

| Threshold | Coverage | Accuracy on auto-routed | Errors auto-routed |
|---:|---:|---:|---:|
| 0.65 | 77.5% | 81.2% | 519 |
| 0.70 | 73.0% | 82.2% | 463 |
| **0.80** | **62.5%** | **85.0%** | 334 |
| 0.90 | 47.0% | 89.4% | 177 |

**Per-class calibration matters more than the global number.** Global ECE is
0.0803, but `returns_and_exchanges` has an ECE of 0.1948 — 2.4x worse. A single
global threshold therefore treats a well-calibrated queue and a badly
calibrated one identically. Per-class thresholds are the obvious fix.

Validation-split figures, for comparison:

| Threshold | Auto-routed | Accuracy on auto-routed |
|---:|---:|---:|
| 0.70 | 71.8% | 83.4% |
| 0.75 | 66.5% | 85.0% |
| **0.80** | **61.8%** | **86.5%** |
| 0.85 | 56.0% | 88.5% |
| 0.90 | 48.9% | 90.3% |

**Calibration:** ModernBERT's expected calibration error is 0.0841. The
zero-shot model measured 0.2896 on the same rows — 3.4x worse. This matters
more than the accuracy gap, because the routing layer gates on confidence: a
miscalibrated model does not just make mistakes, it makes them while claiming
to be certain.

The `clean_v1` figures are reproducible from the published training run:
[`trainer/checkpoint-3117/trainer_state.json`](https://huggingface.co/shubhamjoshipro/opspilot-routing-modernbert-base-clean-v1/raw/main/trainer/checkpoint-3117/trainer_state.json)
in the model repository records `eval_accuracy` 0.73133, `eval_macro_f1`
0.56304 and `eval_weighted_f1` 0.71272 at epoch 3, with `training_config.json`
confirming the run name, label map and seed.

**Read the taxonomy column before the accuracy column.** The jump from 0.5229
to 0.7313 is *not* a pure modeling gain — it combines a real improvement with a
relabeling that merged four overlapping queues into two. A 7-class problem is
easier than a 10-class one. The honest claim is that queue design mattered as
much as architecture, which is itself the more interesting finding.

Two caveats stated plainly:

- **The splits are not consistently recorded.** The `clean_v1` and Jev numbers
  are both validation, so that comparison is like-for-like. The TF-IDF figure
  is test. Which split produced the 10-class ModernBERT result was never
  written down, so treat the 0.5229 to 0.7313 delta as indicative rather than
  exact until it is re-measured.
- **Macro-F1 lags accuracy badly** in every run. At 0.5630 against 0.7313, the
  `clean_v1` model is carried by the majority queue and is weak on the small
  ones. Accuracy alone overstates how well this works.

## What the routing layer actually does

A classifier alone is not a product. Every prediction passes through
`routing.py`, which combines model confidence with deterministic risk rules:

| Condition | Route |
|---|---|
| Escalation risk >= 0.80 | `human_review` |
| Policy-sensitive language or category | `supervisor_review` |
| Category confidence < 0.65 | `human_review` |
| High-priority with sufficient confidence | `priority_queue` |
| Otherwise | `auto_triage_suggestion` |

This is the part that makes a 73%-accurate model usable. Escalation keywords
(`chargeback`, `legal`, `regulator`, `charged twice`) and policy-sensitive
categories override the model entirely — a ticket the classifier is confident
about still goes to a human if it mentions a lawsuit.

## Repository map

```text
backend/                      FastAPI service, ticket CRUD, prediction persistence
frontend/                     Operator-facing Streamlit console
verticals/ticket-intelligence/
  ml/ticket_intelligence/     Training, evaluation, routing, error analysis
    jev_benchmark/            Zero-shot decision-model benchmark (see below)
  docs/ML_RESULTS_REPORT.md   Full results, confusion matrices, error analysis
  ml/.../MODEL_CARD.md        Intended use, limitations, failure modes
docs/experiments/             Experiment write-ups
data/                         Dataset regeneration and policy documents
```

## Dataset

Regenerated from the public `Tobi-Bueck/customer-support-tickets` set. English
only, exact duplicates removed, normalized to a fixed schema.

| Split | Rows |
|---|---:|
| Train | 16,622 |
| Validation | 3,562 |
| Test | 3,563 |

Stratified by category, `random_state=42`, saved to disk so every model is
measured on identical rows.

**Leakage control:** the dataset carries a `reference_answer` field written
*after* a ticket is resolved. It is excluded from every model input. Using it
would inflate accuracy substantially and invalidate the results.

This is a public benchmark dataset, not private customer data.

## The Jev experiment

A controlled test of whether a zero-shot typed-decision model can replace a
fine-tuned encoder on this task.

**It cannot — not here.** Jev scored 0.5458 against the fine-tuned model's
0.7294 on the same validation rows, and did not clear the 0.5946
majority-class baseline. On a paired test the fine-tuned model is exclusively
correct on 883 tickets to Jev's 229 (McNemar p = 5.5e-91).

Calibration was the sharper failure: ECE 0.2896 against ModernBERT's 0.0841.
Where Jev reported 0.98 confidence, actual accuracy was 0.65.

The result is worth keeping precisely because it is negative, and because the
likely cause is informative: a fine-tuned model learns *this dataset's filing
conventions*, which no zero-shot model can infer from a prompt.

Full write-up, methodology and next steps: **[docs/experiments/jev_vs_modernbert.md](docs/experiments/jev_vs_modernbert.md)**

## Experimental protocol

Development on validation, one locked evaluation on test, bootstrap CIs on
headline metrics, McNemar for paired model comparisons, and calibration
reported alongside accuracy wherever confidence drives a routing decision.

The experiment log — including hypotheses and success criteria written before
each run, and the queued experiments ranked by expected value — is in
**[docs/experiments/README.md](docs/experiments/README.md)**.

## Implementation status

| Capability | Status |
|---|---|
| FastAPI backend, ticket CRUD | Implemented |
| Hugging Face routing service | Implemented |
| Prediction persistence, model metadata | Implemented |
| Alembic migrations | Implemented |
| Dashboard APIs | Implemented |
| Streamlit operator console | Implemented |
| Confidence-gated routing rules | Implemented |
| Zero-shot benchmark harness | Implemented |
| Human review records and overrides | Planned |
| Policy retrieval / RAG | Planned |
| Response drafting | Planned |
| Authentication and permissions | Planned |

## Known limitations

Stated up front rather than buried:

- **Priority prediction is weak** (0.5240). Real priority depends on SLA,
  customer tier and business impact — none of which are in the ticket text.
  This is a data problem, not a tuning problem.
- **Queue labels genuinely overlap.** The dominant error is bidirectional
  confusion between `customer_general` and `technical_product_support`. This
  caps every model tested and is the strongest open lead.
- **Escalation risk is rule-derived, not observed.** The dataset has no real
  escalation outcomes, so risk labels are policy heuristics. They should not be
  presented as ground truth.
- **Auto-routing coverage is low at high precision.** At a 0.65 confidence
  threshold the v1 baseline auto-routes about 1% of tickets. Raising coverage
  without losing precision is the core product problem.
- English only.

## Roadmap

Ordered by expected value, not by ease.

1. **Test the label-noise hypothesis.** Hand-label 50 of the
   `customer_general` / `technical_product_support` disagreements blind. If the
   labels are ambiguous to a human, every reported ceiling is a dataset
   artifact and the 73% partly measures memorized convention. Costs an hour.
2. **Record the 10-class ModernBERT split.** It is the one number in the table
   whose provenance is unknown, and it anchors the taxonomy comparison.
3. **Re-measure the 10-class run** so the taxonomy delta rests on a recorded
   split rather than an assumed one.
4. **Add metadata features** (`ticket_type`, `tags`, channel) — the current
   models use text alone and priority especially needs more.
5. **Raise auto-route coverage** at fixed precision. This is the number that
   determines whether the system saves anyone time.

## Running it

```bash
pip install -r requirements.txt
uvicorn backend.app.main:app --reload
```

Dataset regeneration and training entry points are documented in
[verticals/ticket-intelligence/README.md](verticals/ticket-intelligence/README.md).

## Intended use

Decision support for human operators. Not autonomous action. The system does
not make final decisions on refunds, legal or compliance matters, account
enforcement, or anything customer-facing without review — see the
[model card](verticals/ticket-intelligence/ml/ticket_intelligence/MODEL_CARD.md).
