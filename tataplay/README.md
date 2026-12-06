# Tata Play Subscriber Retention & Support Copilot

## Overview

One repository, four connected Parts, all on synthetic data.

| Part | What it does | Code | Main outputs |
|---|---|---|---|
| A | Audit, clean and store the raw exports; four SQL queries | `part_a.py`, `sql/queries.sql` | `data/clean/*.csv`, `data/tataplay.db` |
| B | Churn model: no leakage, cross-validated, cost-based threshold | `features.py`, `part_b.py` | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C | K-means segments, Ridge/Lasso spend model, revenue at risk | `part_c.py` | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | Language-model side: client, classifier, extraction, RAG, retention briefs | `llm_client.py`, `part_d_*.py`, `rag.py`, `copilot.py` | `outputs/ticket_*.{csv,jsonl}`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

`generate_data.py` and `mock_llm.py` are the supplied files, committed unmodified. Console output of each run is in `outputs/logs/`.

### Status of this submission (read first)

Everything in Parts A, B and C, and Part D tasks 1-3, was run end to end and matches the brief's references (details below).
Part D tasks 4 and 5 were **written but could not be run in the build environment**, because `chromadb` and `sentence-transformers`
were not installed and package installs were blocked. Consequently `outputs/rag_eval.csv` and `outputs/retention_briefs.jsonl` are **not yet
generated**, and the RAG similarity figures and retention-brief counts are not reported here. Run `python rag.py` and `python copilot.py` (see Reproduce)
and paste their output into the placeholders marked **TO FILL**. Also, `langchain-core` was not installed either: the Part D task 2 and 3 scripts were
executed against a small throw-away stand-in for `langchain_core` (kept outside the repository) that mimics `ChatPromptTemplate`, `partial`, `|`,
`StrOutputParser` and `PydanticOutputParser`. The messages sent to the mock are the ones the real chain builds, but re-run both scripts once with the real
`langchain-core` to confirm the identical numbers.

## Reproduce

```bash
python3.11 -m venv .venv && source .venv/bin/activate     # Python 3.11 or 3.12
pip install -r requirements.txt
python generate_data.py          # last line: generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
python part_a.py                 # Part A  -> data/clean, data/tataplay.db
python part_b.py                 # Part B  -> outputs/churn_model.joblib, outputs/test_scores.csv
python part_c.py                 # Part C  -> outputs/segments.csv, outputs/retention_priority.csv
python demo_client.py            # Part D task 1 demonstrations
python part_d_classify.py        # Part D task 2 -> outputs/ticket_classification.csv
python part_d_extract.py         # Part D task 3 -> outputs/ticket_extractions.jsonl
python rag.py                    # Part D task 4 -> outputs/rag_eval.csv   (set EMBEDDER=onnx to use Chroma's ONNX MiniLM)
python copilot.py                # Part D task 5 -> outputs/retention_briefs.jsonl
```

Versions used for the numbers below: Python 3.13.18, pandas 3.0.5, numpy 2.5.3, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.13.5, requests 2.34.2.
`requirements.txt` pins the versions the brief lists as its reference (it is not a `pip freeze` of this build environment). All Part A-C numbers matched the references with the versions above.
Embedding function for Part D task 4: `SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")` by default, `ONNXMiniLM_L6_V2` with `EMBEDDER=onnx`; state which one you used here: **TO FILL**.

**Live endpoint.** `llm_client.call_llm` uses the offline mock by default. Setting `LLM_MODE=live` makes the same function call `requests.post` against
`https://openrouter.ai/api/v1/chat/completions` with the key read from the environment variable `OPENROUTER_API_KEY` (keep it in a `.env` listed in `.gitignore`; no key is in the code).

## Part A - Data foundation

No missing value was filled in Part A: imputation belongs inside the Part B pipeline, fitted on training rows only, so that no test row can influence it.

**Raw audit (exact references matched).**

| Table | Figure | Value |
|---|---|---|
| subscribers | rows / exact duplicates / distinct ids | 2,415 / 15 / 2,400 |
| | blank `age` / ages outside 10-100 / blank `payment_mode` | 99 / 6 / 116 |
| | distinct raw `city` / `auto_renew` spellings | 22 / 6 |
| | blank `next_cycle_recharge_inr` | 516 (21.37%) |
| recharges | rows / exact duplicates / distinct `recharge_id` | 13,055 / 60 / 12,995 |
| | non-numeric `amount_inr` / distinct raw `status` / orphan subscriber ids | 366 / 6 / 10 |

Per-column dtypes and missing percentages are in `outputs/logs/part_a.log`.

**Cleaned.** subscribers: 2,400 rows; city Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; `auto_renew` No 1,355 / Yes 1,045;
104 missing `age`, 114 missing `payment_mode`; 514 churned (21.42%). recharges: 12,985 rows (success 11,442, failed 1,422, pending 121), no missing amount.

**SQL queries** (`sql/queries.sql`; results in `outputs/logs/part_a.log`). Churn rate per plan runs from 26.32% (Basic Lite) down to 11.40% (Premium Plus);
failed-recharge share per payment mode is 10.4-11.5% with no strong mode effect; the top failure counts are TP00387 and TP00909 with 5 each; churned subscribers have shorter tenure in every city.

## Part B - Churn prediction

**Framing.**

| Question | Answer |
|---|---|
| Decision driven | Which subscribers get a retention offer before they cancel in April 2026 |
| Who acts | The retention desk, who call or offer a deal to flagged subscribers instead of waiting |
| Target column | `churned` |
| Target type | Category (binary: 1 = leaves, 0 = stays) |
| Cost of a wrong prediction | Missed churner INR 1,200; needless offer INR 300 |

Class balance: 514 of 2,400 churned (21.42%).

**Modelling table and split.** 12 numeric features (`recency_days` missing for 76 subscribers; subscribers with no recharge rows get 0 for both counts) + 4 categorical (`city`, `plan_id`, `payment_mode`, `auto_renew`). Split: `train_test_split(test_size=0.2, stratify=y, random_state=42)` then `test_size=0.25, stratify, random_state=42` on the rest: 1,440 / 480 / 480 rows with 308 / 103 / 103 churners.
Training rows fit and tune; the validation set chooses thresholds and the model; the test set is used once at the end.

**Leakage.** `closure_request_logged` (written while a subscriber is leaving) and `next_cycle_recharge_inr` (known only after the next cycle) do not exist at prediction time and are excluded from every model.
Random forest on validation: with them accuracy 0.983, F1 0.961; without them accuracy 0.823, F1 0.514. The leaky score is not shippable: it is measuring the outcome through columns that are only filled in after the subscriber has already decided to leave, so it would collapse on live subscribers.

**Preprocessing (fit on training rows only).** 31 output columns; learned median age 38.0; scaler mean tenure 22.65 versus full-data mean 22.46 (the scaler saw only the 1,440 training rows, a different sample from all 2,400); no NaN left after the transform.

**Baselines and overfitting (validation).**

| Model | Train acc | Val acc | Precision | Recall | Churn F1 |
|---|---|---|---|---|---|
| Majority ("stays") | 0.786 | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.833 | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision tree (unrestricted) | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Random forest (100 trees) | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| Validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | 0.545 | 0.488 | 0.489 | 0.468 | 0.440 |

Validation F1 peaks at depth 6 (0.545) while training accuracy keeps rising: the widening gap shows the tree is memorising training rows. A greedy tree keeps splitting on the best local gain until leaves are pure, so deep leaves fit noise in a few subscribers rather than a pattern that repeats.

**Cross-validated tuning** (`StratifiedKFold(5, shuffle=True, random_state=42)`, `scoring="f1"`, training rows only).

| Model | Combinations / fits | Best parameters | CV F1 | Std |
|---|---|---|---|---|
| Logistic regression | 5 / 25 | C=100 | 0.507 | 0.035 |
| Random forest | 45 / 225 | max_depth=8, max_features=5, n_estimators=100 | 0.439 | 0.061 |

Logistic regression is more consistent across folds (std 0.035 vs 0.061), which matters because a model whose score swings by fold gives an unreliable estimate of how it will behave on next month's subscribers.

**Threshold by cost, then one look at the test set.** Validation-optimal threshold: random forest 0.30 (cost INR 53,100), logistic regression 0.20 (INR 56,400). Reference policies on the test set: no action INR 123,600; offer everybody INR 113,100.

| Test set | TN / FP / FN / TP | Precision | Recall | F1 | Cost (INR) | % of no-action |
|---|---|---|---|---|---|---|
| Random forest @0.30 (selected) | 310 / 67 / 29 / 74 | 0.525 | 0.718 | 0.607 | 54,900 | 44.4% |
| Logistic regression @0.20 | 275 / 102 / 17 / 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41.3% |

**Selected model: random forest**, chosen on validation cost (53,100 vs 56,400), not on the test result. The two models are close, since the validation cost curve is nearly flat. The forest captures non-linear effects and interactions without hand-crafting; its cost is that it is harder to explain than a logistic regression whose coefficients the retention desk can read directly. The logistic regression is the sensible fallback if explainability outweighs the small cost difference. Bars on test: cost 54,900 ≤ 74,160, recall 0.718 ≥ 0.55, F1 0.607 ≥ 0.50, all met.

**Explanation.** Top-5 random-forest importances: `support_calls_90d` 0.196, `recency_days` 0.091, `tenure_months` 0.082, `n_success_6m` 0.079, `hd_hours_per_week` 0.067.
Logistic-regression signs (standardised): `support_calls_90d` +1.075 (more support calls, more likely to leave: unresolved problems), `tenure_months` -0.511 (long-standing subscribers are stickier), `n_failed_6m` +0.211 (failed recharges signal payment friction).

**Persistence.** The selected pipeline is saved with `joblib.dump` to `outputs/churn_model.joblib`; reloading reproduces the test probabilities exactly (verified `True`). `outputs/test_scores.csv` has 480 rows with `subscriber_id, churn_probability, churned`.

**No test leakage.** No imputer, scaler, encoder or threshold search saw test rows. Order of use: (1) train: fit preprocessing, cross-validated tuning; (2) validation: leakage experiment, baselines, depth sweep, threshold search, model selection; (3) test: scored once, after the threshold and model were fixed.

## Part C - Segments, spend model, revenue at risk

**K-means** (3 standardised columns, all 2,400 subscribers).

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Inertia | 3728.2 | 2813.0 | 2193.9 | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| Silhouette | 0.420 | 0.346 | 0.340 | 0.343 | 0.344 | 0.364 | 0.336 |

Inertia always falls as K grows (more centroids can only sit closer to the points), so K=8 beats K=2 by construction; K=2 has the best silhouette because the data split cleanly into a loyal and a new/low-spend half, while finer splits cut through dense regions. Neither fact alone picks K: inertia keeps falling and silhouette ignores business meaning, so I read the elbow (drops shrink after K=4: 915, 619, 413, 279...) and chose **K=4** because the silhouette is within 0.01 of K=3 and K=5 and four segments map to four distinct actions.

**Segments (K=4).** Cluster numbers are only labels with no order.

| id | Name | Size | Mean tenure | Weekly hours | Monthly recharge | Churn | Action |
|---|---|---|---|---|---|---|---|
| 0 | Value Seekers | 593 | 23.6 | 7.1 | INR 301 | 22% | Low-price add-on bundles, upgrade path to Standard HD |
| 1 | Loyal Households | 543 | 34.2 | 22.2 | INR 560 | 13% | Loyalty rewards, pack upsell for family viewing |
| 2 | **Premium** | 480 | 34.2 | 33.6 | INR 942 | 11% | Priority support, early access to HD/sports add-ons |
| 3 | **At-Risk** | 784 | 6.3 | 14.9 | INR 514 | 33% | Auto-renew setup, retention offer on early warning signs |

**New subscriber** (tenure 4, 15 h/week, INR 520), by hand: scaled = (-1.2063, -0.3226, -0.1429); Euclidean distances to the centroids 1.708 / 2.094 / 3.117 / 0.153 → nearest is segment 3 (At-Risk) at 0.153, next nearest 1.708; `kmeans.predict` also gives segment 3. `outputs/segments.csv` has 2,400 rows.

**Collinearity.** Pairs above |0.9|: hours-HD 0.979, hours-sports 0.947, hours-channels 0.938, HD-sports 0.927, HD-channels 0.921 (sports-channels 0.891 is below the line).

**Spend model** (churned = 0 only; 1,508 train / 378 test rows).

| Model | Best alpha | CV R² | Test R² | MAE | RMSE |
|---|---|---|---|---|---|
| Linear | - | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso sets exactly zero: `tenure_months`, `hours_watched_per_week`, `channels_watched`. Several viewing features carry nearly the same information as `hd_hours_per_week` and `sports_hours_per_week`, so once one correlated feature is in, the others add almost no extra fit; the L1 penalty charges for every non-zero coefficient, so it keeps one representative and drops the redundant ones.

**Stability** (five random 80% subsamples of the training rows, coefficient of `hours_watched_per_week` on standardised data): linear regression -5.73, -1.71, -4.84, -7.74, -4.73 → std (ddof=0) **1.945**; Ridge(alpha=30) 13.26, 15.55, 13.58, 13.02, 13.79 → **0.896** (with ddof=1: 2.175 vs 1.001). Plain least squares has no way to decide how to split credit between correlated features, so its individual coefficients (even their sign) swing with the sample; individual coefficients should not be interpreted when features are strongly correlated, only the combined prediction.

**Revenue at risk.** `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr` with the Ridge pipeline (alpha 0.01) for all 480 test subscribers. The top 15 (`outputs/retention_priority.csv`) sum to **INR 8,716.53**, and **12 of the 15 actually churned** (base rate 21%; bar ≥ 9). This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D - Support Copilot

### Task 1 - Reliable client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` builds the headers and payload (model `openai/gpt-4o-mini`), calls `mock_llm.post` by default, returns text only on 200, retries 429 at most 3 times waiting `0.05 × 2**n` s before retry n, raises `LLMError` immediately for 400/401/404, and logs a warning when `finish_reason` is `length`. Every function has a docstring. Demonstrations (`demo_client.py`, `mock_llm.reset()` before each):

| | Result |
|---|---|
| (a) no Authorization header / wrong URL | 401 / 404 (client raises `LLMError` for both) |
| (b) `max_tokens=3` | `finish_reason` = `length` (reply cut to "I am") |
| (c) memory | alone: "I do not know your name."; with the earlier turn plus an assistant reply: "Your name is Asha." The model has no memory: the caller must resend the history. |
| (d) 30 simple calls | exactly 3 rate-limited responses recovered; 33 calls to `post` in total |

### Task 2 - Prompt design and few-shot classification (146 readable tickets)

| Prompt | Valid labels | Correct | Recovered rate limits |
|---|---|---|---|
| Weak | 0 / 146 | 0 | 18 |
| Strong zero-shot | 146 / 146 | 123 (84.25%) | 18 |
| Few-shot (13 examples) | 146 / 146 | 142 (97.26%) | 18 |

The four tickets few-shot still gets wrong:

| Ticket | True | Predicted | Text |
|---|---|---|---|
| T0041 | plan_change | billing | "... My last recharge went through fine, now I want to move to the Premium plan." |
| T0094 | cancellation | signal | "I want to cancel my subscription because the picture keeps freezing." |
| T0110 | signal | cancellation | "... I do not want to cancel, but there is no signal since last night." |
| T0136 | signal | cancellation | "... I do not want to cancel, but there is no signal since last night. Please help." |

Each mentions two intents, and the model keys on the wrong one. Fix: add few-shot examples of mixed tickets labelled by the main request (and negations like "I do not want to cancel"), and instruct the model to label the customer's primary request; alternatively let the model return a ranked list of labels for a human to confirm.
Chain-of-thought is worth its extra tokens when the answer needs multi-step reasoning (arithmetic, policy rules combined with facts, ambiguous cases); it is not needed here because the label comes from a few cue words and the output is a single token.

### Task 3 - Validated extraction with retry (150 tickets)

Pydantic on hand-made inputs: `urgency="3"` is converted to the integer 3; `urgency=9` raises `ValidationError` (field `urgency`, type `less_than_equal`); `category="refund"` raises `ValidationError` (field `category`, type `literal_error`).

| Outcome | Count |
|---|---|
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| manual_review (the four `...` tickets) | 4 |

First-attempt failures: 32 in total - 16 not valid JSON (12 chatty prose, 4 unreadable tickets) and 16 valid JSON that breaks the schema (6 with urgency 7, 10 with a category outside the list). 23 rate-limited responses were recovered. Among the 146 valid records, 31 have `wants_refund` true and 75 have a null `subscriber_id`.
In production a `manual_review` ticket goes to a human queue with the ticket text and the failed attempts attached, is never silently dropped or auto-answered, and its count is monitored so a rise flags a prompt or model problem.

### Task 4 - Retrieval-augmented policy assistant

Verified without Chroma: `chunk_text(400, 60)` gives **13 chunks** (cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2); `chunk_text(200, 30)` gives **25 chunks**. The keyword baseline gets **9 of 12** top-1 files right. With the ungrounded prompt every question gets the same invented answer ("... usually processed within 3 working days and the fee is typically INR 500.").

**TO FILL after `python rag.py`** (embedder used: ______): top-3 file hits __/12; top-1 file __/12; answerable top-1 similarity range __ to __ (mean __); unanswerable similarities __, __, __, __; calibrated threshold __ and its margin (window between ranges __); grounded answers containing the expected fact __/12; unanswerable questions given the exact fallback __/4; at 200/30: top-3 chunks contain the fact __/12 and grounded answers contain it __/12; the two-sentence explanations (why meaning-based search beats keyword matching, which unanswerable question comes closest to an answerable one, why smaller chunks lost information) should be written from those numbers.

### Task 5 - Retention Copilot (`copilot.py`)

`build_brief` reads tenure and failed recharges with SQL, rebuilds the full feature row with the shared `features.build_features`, converts `None` to NaN, re-scores with `outputs/churn_model.joblib` and asserts agreement with the file probability to 4 decimals, derives the risk band (High ≥ 0.40, Medium ≥ 0.20), retrieves 3 policy chunks, calls the model, validates with Pydantic `RetentionBrief` (retry with `VALIDATION ERROR`), and checks that `subscriber_id` and `risk_band` match and `policy_source` is a real policy file.
The rule being verified: High with ≥ 3 failed recharges → auto-renew setup call + 7 day grace extension; otherwise High with tenure ≥ 12 → loyalty discount of 15 percent; otherwise High → free add-on pack for 2 months; Medium/Low → no offer.

Plumbing was checked here with a stand-in TF-IDF retriever (not committed, nothing written to `outputs/`): all 15 SQL reads, the 4-decimal re-score assertions and the validations passed. Note TP01015's probability is 0.4021, just above the 0.40 cut-off, so it is High in this build and the counts below can differ by one from the brief's illustrative 13 / 2 split.

**TO FILL after `python copilot.py`:** briefs valid __/15; per risk band __; per distinct recommended action __; rule-check table (subscriber, probability, band, tenure, failed recharges, action, rule matches, source).

## Limitations and Next Steps

1. **Synthetic data.** Relationships were generated by a known formula, so accuracy numbers say little about real Tata Play behaviour.
2. **Single time window.** One observation window (Oct 2025 - Mar 2026) and one outcome month; no check that the model holds up over time or across seasons.
3. **Deterministic mock instead of a real model.** The mock follows rules (keywords, fixed failure patterns), so the classifier, extraction and brief results show the pipeline works, not how a real LLM behaves; the live switch is untested here.
4. **Test-set-based priority list.** The top-15 list uses subscribers whose outcomes are already known, so "12 of 15" illustrates the method and is not a forward-looking result.
5. **Thin retrieval-threshold margin.** The gap between the lowest answerable and highest unanswerable top-1 similarity is small (about 0.03 in the brief's reference), so a different embedding build could flip a borderline question; report flips rather than hide them.
6. **Not run in the build environment.** Part D tasks 4-5 and the real `langchain-core` path have not been executed here (see Status above).
7. **Part A queries.** `sql/queries.sql` holds four queries I designed myself; compare them with the brief's four query specifications.

Next steps: re-run on a rolling window, calibrate probabilities, replace the mock with a live model behind `LLM_MODE=live`, and track `manual_review` and rejected-question rates in production.
