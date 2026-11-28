# 1. Introduction and problem statement

NovaCart is a fictional direct-to-consumer retailer operating in India. Like most D2C brands, its
growth problem is not the first purchase but the second: customers acquire cheaply through paid
social and affiliate channels, then quietly disappear. This capstone builds the data engineering
and visualization foundation that lets a retention team find those customers **before** they leave.

## 1.1 Problem statement

Given a customer snapshot at a fixed cutoff date and only the behaviour observed up to that date,
predict which customers will place **no order in the following 90 days**, and present the result in
a form that a retention analyst can act on. The project must also produce a trustworthy,
reproducible data trail: every cleaning decision, feature definition and model choice has to be
traceable to an artefact in the repository.

## 1.2 Objectives

1. Generate a complete synthetic e-commerce dataset with realistic latent structure and seeded defects.
2. Establish a declarative data contract and prove that it detects the seeded defects.
3. Clean, validate and warehouse the data with an auditable log.
4. Explore the data with finding-led visualizations and identify the retention cliff.
5. Engineer RFM, rolling-window, calendar, text and aggregate features without label leakage.
6. Train and compare three candidate models with cross-validation and honest hold-out evaluation.
7. Explain predictions, register the champion, and publish an interactive and a static dashboard.
8. Wrap the whole workflow into reusable modules, a one-command CLI, tests and documentation.

## 1.3 Research questions

| Question | Answer developed in |
|---|---|
| How large is the 90-day churn problem? | Notebook 02, dashboard overview |
| Which acquisition channels produce durable customers? | Notebook 02, channel table |
| Where in the lifecycle does retention break? | Notebook 02, cohort retention |
| Which behaviours precede churn? | Notebook 03 correlations, notebook 04 importance |
| Can a model rank customers well enough for a small retention queue? | Notebook 04, lift table |
| Is the result reproducible and leak-free? | Notebook 05, manifests, leakage audit, tests |

## 1.4 Constraints and scope

- **Only synthetic data.** No real customer, transaction or support record is used anywhere. The
  generator and its seed are part of the submission.
- **Offline reproducibility.** All dependencies are pinned by `uv.lock`; the static dashboard and
  EDA profile are self-contained HTML files that need no server or network.
- **Single-tenant.** The project demonstrates the workflow, not a production multi-tenant service.

## 1.5 Deliverables

| Category | Artefacts |
|---|---|
| Code | `src/novacart/` (21 modules), `dashboard/app.py`, `conf/*.yaml`, `tests/` |
| Evidence | 5 executed notebooks, 12 evaluation figures, 4 HTML reports, 8 screenshots |
| Data | raw extracts, cleaned parquet tables, SQLite warehouse, 10,687-row modelling dataset |
| Models | 3 candidate pipelines, champion `churn_pipeline.joblib`, metadata and model card |
| Documentation | this report (Markdown + DOCX) and the repository README |

---

# 2. Design of the solution

## 2.1 Architecture

```text
generate_data.py (seed 42)
        |
        v
data/raw: customers.csv, products.csv, orders.csv, support_tickets.csv, web_sessions.json
        |
        +--> mock FastAPI /api/v1/sessions --> flatten nested JSON
        |
        v
conf/schema.yaml --> validate (raw: 16 errors) --> clean + CleaningLog --> validate (clean: PASS)
        |
        v
SQLite warehouse -- CUSTOMER_BASE_SQL (cutoff-filtered) --> customer_base (12,000 x 27)
        |
        v
automated EDA profile + finding-led plots +rfm/window/datetime/text features
        |
        v
label (90-day forward window) --> modelling_dataset (10,687 x 68)
        |
        v
ColumnTransformer + SMOTE + estimator x3 --> 5-fold CV --> champion --> hold-out tests
        |
        v
MLflow runs + model registry --> joblib artifact + metadata + model card
        |
        v
Streamlit (4 pages) + standalone HTML dashboard
```

Every stage is a callable function in `novacart.pipeline`, exposed through
`python -m novacart.cli --stage <name>`. The notebooks call the same functions, so there is no
"notebook-only" logic that could silently drift from the production path.

## 2.2 Source data model

| Table | Grain | Raw rows | Key fields |
|---|---|---:|---|
| customers | one row per customer | 12,180 | `customer_id`, `signup_date`, `city`, `acquisition_channel`, `loyalty_tier` |
| products | one row per SKU | 120 | `product_id`, `category`, `unit_price`, `margin` |
| orders | one row per transaction | 76,560 | `order_id`, `customer_id`, `order_ts`, `gross_amount`, `returned` |
| support_tickets | one row per ticket | 6,974 | `ticket_id`, `customer_id`, `created_at`, `sentiment_score`, `notes` |
| web_sessions | nested JSON document | ~15,000 sessions | `customer{}`, `device{}`, `events[]` |

The generator builds a **latent engagement score** (`Beta(2.2, 3.2)`) for every customer and uses
it to drive purchase frequency, loyalty tier, session volume, support friction and churn. This is
what makes the dataset internally consistent: disengaged customers buy less, complain more and
leave. The engagement score itself is never written to disk — a model only sees its downstream
consequences, exactly as in a real business.

## 2.3 Label design and temporal split

- Cutoff: **2025-03-31**. Every feature is computed from events `<= cutoff`.
- Label: `churned = 1` if an activated customer places no order in `(cutoff, cutoff + 90 days]`.
- Never-converted sign-ups (8 % of the generated base) are retained in the raw data but excluded
  from the cohort, because labelling them "churned" would be meaningless.
- The generator emits future-window orders **only for non-churners**, so the observed data and the
  label agree by construction.
- Result: 10,687 rows, 1,113 churners, base rate **10.41 %**, 52 model inputs.

Because the positive class is small, accuracy is not a useful headline metric. Evaluation uses
PR-AUC, ROC-AUC, precision/recall at an explicit threshold, calibration and decile lift.

## 2.4 Leakage controls

| Control | Implementation |
|---|---|
| Post-outcome CRM fields | `account_status`, `last_contact_outcome`, `cancellation_reason` listed in `conf/config.yaml`; `features/build.py` asserts they are disjoint from `ALL_FEATURES` |
| Future orders in aggregates | `CUSTOMER_BASE_SQL` filters `order_ts <= :cutoff` and `created_at <= :cutoff` |
| Future orders in window features | `window_features(orders, cutoff)` filters before computing counts and spend |
| Vocabulary / scaler leakage | imputation, log transform, one-hot encoding, TF-IDF and SMOTE are inside the sklearn `Pipeline`, fitted on training folds only |
| Target-derived text | ticket notes are generated from friction, not the label; see section 6.2 |

## 2.5 Technology choices

| Choice | Reason |
|---|---|
| **uv** + `uv.lock` | one tool installs Python and all 160 pinned packages; no system interpreter required |
| pandas + SQLAlchemy/SQLite | pandas for flexible cleaning, SQL for auditable customer-level aggregation (Unit 1 covers both) |
| FastAPI mock server | nested JSON acquisition demonstrates API ingestion and flattening without external services |
| Custom validation engine | declarative YAML rules with pass/fail records; deterministic and testable, unlike an opaque profiler |
| Custom HTML EDA profile | offline, reproducible profiling across raw tables; no network dependency |
| scikit-learn + imblearn | standard pipelines with SMOTE inside folds, three comparable estimators |
| SHAP + permutation importance | global and raw-input explanations for non-technical stakeholders |
| MLflow with SQLite backend | run tracking **and** model registry in a single local file |
| Streamlit + Plotly | interactive dashboard; Plotly's `to_html` gives a portable single-file export |
| Dask | scaling demonstration with explicit lazy/compute semantics, without claiming a fictional speed-up |
| pytest | 40 automated checks across cleaning, validation, features, pipelines, registry, API and EDA |

---

# 3. Implementation — data handling and feature engineering

## 3.1 Acquisition and API ingestion

`generate_data.py` emits four CSV extracts and a nested JSON session log. `acquire.py` loads CSVs
with dtype hints and logs each load; `api_server.py` serves `/health` and a paginated
`/api/v1/sessions` endpoint from the same JSON file. `flatten_sessions()` normalises the nested
`customer`, `device` and `events[]` objects into tidy session and event frames. This covers both
file-based and API-based acquisition in one project.

## 3.2 Profiling and the data contract

`inspect.py` reports shape, dtypes, missingness, cardinality and duplicates; `eda.automated_profile`
writes a 166 KB HTML profile of the raw tables. `conf/schema.yaml` declares required columns,
dtype families, allowed vocabularies, numeric ranges and business rules.

The contract is evaluated **before and after** cleaning:

| Stage | Rules | Passed | Failed (error) | Failed (warning) | Status |
|---|---:|---:|---:|---:|---|
| Raw | 61 | 45 | 16 | 0 | FAIL |
| Clean | 64 | 63 | 0 | 1 | PASS |

Testing the contract on dirty data matters: a contract that only ever passes has not been tested.
The remaining clean-data warning concerns 47 orders whose amount exceeds list price × quantity by
more than 60 %; these are legitimate bulk/custom orders and are deliberately retained rather than
deleted. Referential-integrity checks pass for all 75,423 orders and all tickets.

![Raw data quality report](screenshots/data_quality_raw.jpeg)

## 3.3 Cleaning with an audit trail

`clean.py` implements pure cleaners that return new frames and record every intervention in a
`CleaningLog`, exported to `reports/cleaning_log.csv`.

| Defect | Treatment | Rows / values |
|---|---|---:|
| Exact duplicate customers | dropped | 180 |
| Exact duplicate orders | dropped | 758 |
| Unparseable order timestamps | dropped | 379 |
| Mixed date formats | format ladder (ISO / dd-mm-yyyy / dd Mon yyyy) | parsed |
| Malformed / uppercase e-mail | normalised, malformed → NA | 354 |
| Sentinel age (999 / negative / >100) | NA, then city-median imputation | 81 + 441 |
| Wrong product category | looked up from products | 1,513 |
| Non-positive quantity | clipped to 1 | 151 |
| Negative / zero gross amount | refunds flagged, others recomputed | 375 + 751 flags |
| Sentinel shipping days | replaced by median | 151 |
| Sentinel resolution hours / out-of-range sentiment | median / clipped | 34 + 34 |
| Missing ticket notes | empty string | 418 |

In total 1,317 unusable rows are removed and roughly 3,500 values are repaired. No repair is
silent: the log is a first-class project artefact.

## 3.4 Warehouse

Clean tables are written to parquet and loaded into SQLite. `CUSTOMER_BASE_SQL` builds a
customer-level table of 12,000 rows × 27 columns with lifetime orders, revenue, returns, ticket
counts, sentiment and recency. The cutoff filter is inside the SQL, not applied later, which makes
it impossible for a downstream user to accidentally aggregate the label window.

## 3.5 Exploratory analysis

Notebook 02 turns charts into findings:

| Finding | Evidence |
|---|---|
| Churn is a **10.41 %** base-rate problem | target balance; accuracy of "never churn" would already be 89.6 % |
| Social (12.1 %) and affiliate (11.2 %) channels churn fastest; referral slowest (8.3 %) | channel table |
| Retention falls from 100 % in month 0 to ~30 % in month 1, then decays to ~22 % by month 9 | cohort heatmap |
| `orders_180d` (−0.35), `revenue_180d` (−0.32), `orders_90d` (−0.31) and `recency_days` (+0.30) are the strongest target correlations | Spearman table |
| Champions churn at 2.3 % and hold ₹26.3 M of lifetime revenue; Hibernating customers churn at 24.7 % | RFM segment table |
| Gold (2.1 %) and Platinum (2.2 %) tiers are far stickier than Bronze (19.2 %) | loyalty tier table |

The cohort analysis revealed a defect in the first implementation: cohort/month cells with zero
activity were omitted, which inflated later-month averages. The function now emits a complete grid
with explicit zeros; the corrected curve is monotonic and is the one shown in the notebook and
dashboard.

## 3.6 Feature engineering

`src/novacart/features/` contains 52 model inputs in six groups:

| Group | Examples |
|---|---|
| RFM and rate features | `recency_days`, `orders_total`, `orders_per_month`, `avg_order_value`, `rfm_score`, `rfm_segment` |
| Rolling windows and trend | `orders_30d/60d/90d/180d`, `revenue_90d`, `order_trend`, `max_order_gap_days` |
| Calendar and tenure | `signup_month_sin/cos`, `signup_quarter`, `signup_is_weekend`, `tenure_days` |
| Support | `tickets_total`, `avg_sentiment`, `avg_resolution_hours`, `days_since_last_ticket`, `ticket_text` |
| Order behaviour | `avg_discount_pct`, `avg_shipping_days`, `weekend_order_share`, `return_rate` |
| Categorical | `city`, `region`, `acquisition_channel`, `loyalty_tier`, `email_domain` |

The `feature_dictionary()` output (`data/processed/feature_dictionary.csv`) documents every input for
the dashboard and model card. Notebook 03 also demonstrates the cost of a cutoff error: computing
90-day windows at `cutoff + 90 days` changes the recent-activity counts of a large share of
customers — that difference is exactly the leak the pipeline avoids.

---

# 4. Implementation — modelling, evaluation and deployment

## 4.1 Pipelines and candidate models

A single `build_model_pipeline(model_name, use_smote=True)` composes:

1. numeric median imputation + optional log transform for skewed monetary columns,
2. categorical most-frequent imputation + one-hot encoding,
3. TF-IDF for the `ticket_text` document column,
4. SMOTE on the training folds only,
5. one of logistic regression, random forest or histogram gradient boosting.

Using the same preprocessor for all candidates makes the comparison fair.

## 4.2 Cross-validation and champion selection

Champion selection uses mean 5-fold stratified PR-AUC. The hold-out set is touched once, after the
champion is chosen.

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Fit time |
|---|---:|---:|---:|---:|---:|---:|
| **hist_gradient_boosting** | **0.892** | **0.593** | **0.912** | **0.658** | **0.585** | 37.9 s |
| logistic_regression | 0.883 | 0.581 | 0.896 | 0.633 | 0.602 | 4.7 s |
| random_forest | 0.860 | 0.455 | 0.863 | 0.475 | 0.496 | 7.0 s |

Full per-fold results are in `models/fold_metrics.csv`; the comparison table is
`reports/model_comparison.csv`. The logistic baseline is a credible second choice when
interpretability is more valuable than a small PR-AUC gain.

## 4.3 Hold-out operating point

The threshold is tuned on cross-validated F1 (0.2655 for the champion), not on the test set.

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9121 |
| PR-AUC | 0.6577 |
| Precision | 0.5376 |
| Recall | 0.6413 |
| F1 | 0.5849 |
| Brier score | 0.0565 |
| Confusion matrix | TP 143 · FP 123 · TN 1,792 · FN 80 |

## 4.4 Lift and economics

| Decile | Customers | Churners | Churn rate | Lift vs 10.4 % | Cumulative capture |
|---:|---:|---:|---:|---:|---:|
| 1 | 214 | 130 | 60.8 % | 5.82× | 58.3 % |
| 2 | 214 | 48 | 22.4 % | 2.15× | 79.8 % |
| 3 | 214 | 24 | 11.2 % | 1.07× | 90.6 % |
| 4–10 | 1,496 | 21 | 1.4 % | <0.5× | 100 % |

A retention team that can contact the top 214 customers will reach 130 of the 223 churners in the
hold-out set. Risk bands over the full scored cohort are High 980 customers (₹239k revenue at
risk), Medium 510 (₹50k) and Low 9,197 (₹246k).

## 4.5 Explainability

- **Permutation importance** on raw inputs: `orders_per_month` (0.236), `orders_180d` (0.184),
  `recency_days` (0.129), `avg_days_between_orders` (0.127), `max_order_gap_days` (0.083).
- **SHAP** on transformed inputs cross-checks the same story: declining frequency and long gaps
  drive high-risk predictions.
- **Slice analysis** by acquisition channel is reported in notebook 04; recall differences are
  visible to the analyst rather than hidden in the aggregate metric.

The interpretation is consistent with the EDA: churn is a **behavioural** event, not a demographic
one. Channel and tier matter, but activity matters more.

## 4.6 Tracking, registry and deployment

MLflow runs under experiment `novacart-churn` — one per candidate in each training pass — record parameters, CV metrics, hold-out
metrics, plots and the fitted pipeline. The champion is registered as `NovaCartChurn` and exported
as `models/churn_pipeline.joblib` with a JSON metadata sidecar and a Markdown model card covering
intended use, training data, metrics, limitations and leakage controls. Scoring is a single call to
`registry.score_customers()`, which returns risk probability, band and revenue at risk.

## 4.7 Scaling demonstration

`scale_demo.py` reads the 8 MB orders CSV with Dask, computes the same aggregate as pandas, and
times both paths. On this dataset Dask is slower; the notebook reports that honestly and explains
the value of the API: `read_csv` is lazy, `.compute()` triggers work, and partitions bound peak
memory for larger inputs. The equivalence assertion proves the lazy graph returns the same numbers.

---

# 5. Dashboards and visual analytics

The Streamlit application has four pages:

| Page | Question it answers | Key visual |
|---|---|---|
| Executive overview | How big is the problem and where is revenue at risk? | KPI tiles, revenue trend, target balance, cohort heatmap |
| Customer segments | Which customers should we contact? | RFM treemap, recency × value scatter, channel churn bars |
| Churn drivers | Why does the model flag someone? | permutation importance, risk decile lift, score distribution, slice table |
| Data quality | Can we trust the inputs? | validation pass rates, missingness, cleaning log summary |

![Static dashboard — executive overview](screenshots/dashboard_overview.jpeg)

![Static dashboard — customer segments](screenshots/dashboard_segments.jpeg)

![Static dashboard — churn risk and lift](screenshots/dashboard_risk.jpeg)

![Streamlit dashboard — executive overview](screenshots/streamlit_executive.jpeg)

![Streamlit dashboard — churn drivers](screenshots/streamlit_churn_drivers.jpeg)

![Automated EDA profile](screenshots/eda_profile_overview.jpeg)

![Numeric distributions in the EDA profile](screenshots/eda_profile_numeric.jpeg)

The static export (`reports/dashboard_static.html`, 4.8 MB) embeds Plotly and all data in one file,
so a faculty reviewer can open it directly without installing anything or starting a server.
Chart titles are written as findings ("Social churns fastest", "Top decile churns 6× the base
rate") rather than chart types, following the visualization unit's guidance.

---

# 6. Testing, validation and defect resolution

## 6.1 Automated test suite

`uv run pytest -q` reports **40 passed**. Tests are grouped by concern:

| Test module | What it verifies |
|---|---|
| `test_clean.py` | duplicate removal, date parsing, sentinel handling, refund flags, non-destructive cleaners |
| `test_validate.py` | schema rules fire on bad rows, referential checks, report pass/fail accounting |
| `test_features.py` | RFM scores, window cutoff, label window, leakage-column exclusion, feature dictionary |
| `test_pipelines.py` | every preprocessor group transforms, SMOTE inside pipeline, fit/predict shape |
| `test_registry.py` | save/load model, metadata sidecar, `score_customers` output columns |
| `test_versioning.py` | manifest hashes change when data changes, diff reports added/removed columns |
| `test_api.py` | `/health`, pagination and nested JSON flattening through FastAPI `TestClient` |
| `test_eda.py` | correlation ranking, profile generation, tiny-corpus text handling |

## 6.2 Defects found and fixed during development

| # | Symptom | Diagnosis | Fix |
|---:|---|---|---|
| 1 | Raw data failed 16 contract rules | seeded duplicate keys, mixed dates, sentinel ages, negative amounts | cleaners + re-validation; expected behaviour of the contract |
| 2 | `account_status` predicted churn almost perfectly | post-outcome CRM field | explicit leakage list + assertion in `features/build.py` |
| 3 | Window features changed when future data was included | aggregate computed over full history | cutoff filter moved into `CUSTOMER_BASE_SQL` and `window_features` |
| 4 | One-hot feature-name collision on merge | overlapping column names between base and window frames | window features computed first, overlapping base columns dropped |
| 5 | First model scored ROC-AUC 0.93 with `avg_sentiment` importance 0.56 | generator drew sentiment and resolution time **from the label** | friction now derived from latent engagement; honest score 0.912 |
| 6 | Cohort retention curve rose over time | empty cohort/month cells omitted from the table | complete grid with explicit zeros |
| 7 | Plot titles duplicated and overlapped section headings | figure title plus HTML heading | figure titles removed from static export, shortened in Streamlit |
| 8 | One EDA correlation test flaky on tiny fixture | "noise" column accidentally correlated with target | fixture changed to uncorrelated values |

Defect 5 is the most important result of the review process. A high score is not evidence of a
good model; it is evidence that something needs explaining. Checking importance against domain
logic exposed a bug that no schema validator would have caught, because the field was perfectly
well-formed. After the fix, performance dropped from an implausible 0.93 to an honest 0.912 ROC-AUC
and the leading drivers became behavioural — a far more defensible outcome.

## 6.3 Reproducibility checks

- Seed 42 is centralised in `conf/config.yaml`; `uv.lock` pins the environment.
- Four SHA-256 manifests (`raw`, `clean`, `features`, `model`) record row counts, dtypes, git
  commit and Python version. `diff_manifests()` is demonstrated in notebook 05.
- The generator's `_ground_truth.csv` is git-ignored and never read by feature or training code.
- All five notebooks were executed top-to-bottom; none contains an error output. The executed
  outputs are committed so the evidence is visible without re-running.
- The Streamlit app was opened in a browser across all four pages with no console errors; the
  screenshots in section 5 come from that run.

---

# 7. Results and business interpretation

| Question | Result | Recommended action |
|---|---|---|
| Is churn material? | 10.41 % of the cohort in 90 days | treat retention as a first-class KPI, not an exception report |
| Who is most at risk? | Hibernating (24.7 %) and At Risk (15.0 %) segments | trigger a win-back journey on falling 90-day order counts |
| Where to intervene? | retention drops from 100 % to ~30 % after month 1 | focus onboarding in the first 30 days |
| Which channels leak value? | Social 12.1 %, affiliate 11.2 % vs referral 8.3 % | review paid mix and onboarding for those cohorts |
| Can we prioritise? | top decile 5.8× lift, 58 % of churners | a 214-customer weekly queue captures most churners |
| How much revenue is exposed? | ₹535k modelled revenue at risk, ₹239k in the High band | protect Champions/Loyal with service, not blanket discounts |

**Ethics and limitations.** The data is synthetic, so these numbers demonstrate a working method,
not a real business forecast. The fairness slice is limited to acquisition channel because the
synthetic generator has no protected attributes. A production deployment would require consent
management, a wider bias audit, drift monitoring and scheduled retraining. The Dask benchmark is
also intentionally negative at this scale — a reminder not to overstate engineering gains.

---

# 8. Conclusions

The capstone delivers the complete chain from data acquisition to a decision-ready risk score,
entirely on self-generated data. The strongest technical outcomes are:

1. **Trustworthy data foundation** — a data contract that demonstrably fails on dirty input,
   auditable cleaning, content-hashed manifests and referential-integrity checks.
2. **Leakage discipline** — cutoff-filtered SQL, post-outcome field exclusions, fold-local
   preprocessing, and a documented generator-level leak found through feature importance.
3. **Honest evaluation** — cross-validated model selection, a single-touch hold-out, PR-AUC and
   lift appropriate to a 10 % positive class, calibration and slice reporting.
4. **Actionable visualization** — finding-led charts, a four-page Streamlit app and a portable
   offline HTML dashboard with screenshots included in this document.
5. **Reproducible delivery** — pinned environment, one-command CLI, 40 passing tests, five
   executed notebooks, MLflow tracking/registry, model card and DOCX report.

The work covers the four course units: acquisition, cleaning and SQL (Unit 1); visualization and
dashboards (Unit 2); feature engineering, text handling and scaling (Unit 3); and modelling,
pipelines, evaluation and MLOps (Unit 4). The main limitation is the synthetic nature of the data,
which is the correct limitation for a capstone: the engineering is production-shaped, while the
numbers are illustrative.

---

# Appendix A — reproduction commands

```powershell
uv sync --extra dev
uv run python -m novacart.cli --stage all
uv run pytest -q
uv run streamlit run dashboard/app.py
uv run python -m novacart.dashboard_export
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
uv run python docs/build_docx.py
```

To re-execute the notebooks, use the five `nbconvert` commands listed in the repository README.
Expected full runtime is roughly four minutes on a laptop, dominated by notebook execution.

# Appendix B — artefact index

| Artefact | Purpose |
|---|---|
| `conf/config.yaml` | seed, cutoff, label window, leakage list, all paths |
| `conf/schema.yaml` | declarative data contract |
| `data/processed/modeling_dataset.parquet` | 10,687 × 68 ML-ready dataset |
| `data/processed/feature_dictionary.csv` | definitions of all 52 inputs |
| `reports/data_quality_raw.html` / `data_quality_clean.html` | validation evidence |
| `reports/eda_profile.html` | automated raw-data profile |
| `reports/cleaning_log.csv` | every cleaning intervention |
| `reports/model_comparison.csv`, `models/fold_metrics.csv` | CV and hold-out results |
| `reports/feature_importance.csv`, `reports/figures/` | explainability and curves |
| `reports/model_card.md`, `models/churn_pipeline_metadata.json` | deployment documentation |
| `reports/dashboard_static.html` | offline dashboard |
| `docs/screenshots/` | visual evidence used in this report |
| `docs/NovaCart_Capstone_Report.docx` | this document, generated from Markdown |
| `docs/NovaCart_Capstone_Report.pdf` | PDF version of this document |
