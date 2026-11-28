# NovaCart — Customer Retention & Revenue Intelligence

**AML001 capstone · end-to-end data handling, visualization and feature engineering**

NovaCart is a fictional direct-to-consumer retailer. This repository contains a complete,
reproducible workflow that turns raw e-commerce extracts into a churn-risk model and a decision
dashboard: **acquire → validate → clean → warehouse → explore → engineer features → train →
explain → track → serve**.

> **No real data is used.** Every customer, order, product, ticket and session is generated
> locally by `src/novacart/generate_data.py` from a fixed seed (`42`). The generator is part of
> the submission, so the entire dataset can be recreated in seconds.

---

## Results at a glance

| Artefact | Result |
|---|---|
| Raw extracts | 12,180 customers · 76,560 orders · 120 products · 6,974 tickets · ~15k nested sessions |
| Data contract | 16 error-level rules fail on raw data; 63/64 rules pass after cleaning |
| Warehouse | 12,000 customers × 27 columns (SQLite SQL aggregation) |
| Modelling table | 10,687 customers × 68 columns (52 inputs + label + IDs/text) |
| Churn base rate | 10.41 % (no order in the 90 days after 2025-03-31) |
| Champion | `hist_gradient_boosting` (selected on 5-fold CV PR-AUC) |
| Cross-validation | ROC-AUC **0.892** · PR-AUC **0.593** |
| Hold-out | ROC-AUC **0.912** · PR-AUC **0.658** · precision **0.538** · recall **0.641** · F1 **0.585** |
| Business lift | top risk decile churns at **60.8 %** (5.8× base rate) and captures **58 %** of churners |
| Tests | **40 passing** (`uv run pytest -q`) |
| Dashboard | 4-page Streamlit app + single-file HTML export (~4.8 MB, fully offline) |

---

## Quick start

Requires **uv** only (no system Python needed). Tested with CPython 3.12.

```powershell
git clone https://github.com/ayushkindo/novacart-churn-intelligence.git
cd novacart-churn-intelligence
uv sync --extra dev
uv run python -m novacart.cli --stage all
```

That single command regenerates the synthetic data, validates and cleans it, builds the warehouse
and features, trains and registers three candidate models, and exports the champion, metrics and
reports. Expected runtime: ~80 seconds on a laptop.

---

## Execution steps (what to run, in order)

### 1 · Run the pipeline

```powershell
uv run python -m novacart.cli --stage all     # everything
uv run python -m novacart.cli --stage generate # raw synthetic extracts only
uv run python -m novacart.cli --stage clean    # validation + cleaning + warehouse
uv run python -m novacart.cli --stage features # RFM, windows, text, label
uv run python -m novacart.cli --stage train    # CV, MLflow, registry, artifact
```

Individual stages are safe to re-run; every stage writes a content-hashed manifest to
`data/manifests/`.

### 2 · Run the tests

```powershell
uv run pytest -q
```

40 tests cover cleaning rules, validation contracts, feature/label logic, pipelines, the model
registry, data manifests, the mock REST API and the EDA helpers.

### 3 · Re-execute the evidence notebooks

Five notebooks, one per course unit block. They contain the written findings, not just code:

```powershell
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks\01_data_acquisition_and_quality.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks\02_eda_and_visualization.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks\03_feature_engineering.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks\04_modeling_and_evaluation.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks\05_pipeline_and_mlops.ipynb
```

| Notebook | Covers |
|---|---|
| 01 · Data acquisition and quality | source inventory, mock REST API, nested JSON flattening, profiling, raw vs clean data contract |
| 02 · EDA and visualization | KPIs, channel churn, cohort retention, target correlations, RFM segment economics |
| 03 · Feature engineering | RFM, rolling windows, calendar encodings, support text, label, **two leakage audits** |
| 04 · Modelling and evaluation | 3-model CV comparison, calibration, lift, permutation importance, SHAP, slice analysis |
| 05 · Pipeline and MLOps | one-command orchestration, manifests, MLflow registry, deployment artifact, Dask demo |

### 4 · Open the dashboards

```powershell
uv run streamlit run dashboard/app.py         # interactive, 4 pages
uv run python -m novacart.dashboard_export    # reports/dashboard_static.html (offline)
```

The static export is a single self-contained HTML file (Plotly bundled) — open it directly in a
browser with no server and no internet connection.

### 5 · Inspect experiment tracking

```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

Runs contain CV/hold-out metrics, parameters, plots and the registered model `NovaCartChurn`.

### 6 · Rebuild the capstone document

```powershell
uv run python docs/build_docx.py
uv run python docs/build_pdf.py
```

Renders `docs/capstone_report.md` into `docs/NovaCart_Capstone_Report.docx` and
`docs/NovaCart_Capstone_Report.pdf` (cover page, tables, figures, code blocks and page numbers)
without pandoc or Word.

---

## Project structure

```text
novacart-churn-intelligence/
├── conf/                       config.yaml (seed, cutoff, paths), schema.yaml (data contract)
├── dashboard/app.py            Streamlit dashboard: overview, segments, drivers, data quality
├── data/
│   ├── raw/                    synthetic CSV + nested JSON extracts
│   ├── interim/                cleaned parquet tables + SQLite warehouse
│   ├── processed/              ML-ready dataset, label summary, feature dictionary
│   └── manifests/              SHA-256 data manifests (raw / clean / features / model)
├── docs/
│   ├── capstone_report.md      Markdown source of the capstone document
│   ├── build_docx.py           local Markdown → DOCX renderer
│   └── screenshots/            dashboard, profile and validation evidence
├── models/                     champion + candidate pipelines, metrics, model card
├── notebooks/                  01–05 executed notebooks with saved outputs
├── reports/                    data-quality reports, EDA profile, figures, lift, model card
├── src/novacart/                all reusable modules (see below)
├── tests/                      40 pytest tests
├── pyproject.toml              dependencies and extras
└── uv.lock                     locked environment for exact reproducibility
```

`src/novacart/` modules: `generate_data`, `acquire`, `api_server`, `inspect`, `clean`, `validate`,
`versioning`, `warehouse`, `eda`, `features/{rfm,datetime_features,text_features,aggregate,build}`,
`pipelines`, `selection`, `train`, `evaluate`, `explain`, `registry`, `scale_demo`, `pipeline`,
`cli`, `dashboard_export`.

---

## Data design and leakage control

- **Cutoff:** 2025-03-31. All features are computed only from events on or before the cutoff.
- **Label:** `churned = 1` when an activated customer places no order in the following 90 days.
  Future-window orders are generated only for non-churners, so the label is definitional and
  consistent with the source data.
- **Explicit traps:** `account_status`, `last_contact_outcome` and `cancellation_reason` are
  post-outcome CRM fields. `conf/config.yaml` lists them and `features/build.py` asserts they are
  never in the feature matrix.
- **Aggregate cutoff:** the customer-base SQL filters orders and tickets to `<= cutoff`; computing
  those aggregates over full history would leak the future window backwards into the features.
- **Leak found during model review:** the first model scored ROC-AUC 0.93, but `avg_sentiment`
  carried 0.56 permutation importance while every behavioural feature was below 0.06. The
  generator was drawing sentiment and resolution time *from the label*. This was fixed at the
  source: support friction is now a noisy function of latent engagement. Honest performance after
  the fix is reported above. Notebook 03 and the capstone report document the diagnosis.
- **Preprocessing inside the pipeline:** imputation, log transforms, one-hot encoding, TF-IDF and
  SMOTE are fitted inside cross-validation folds, never on the full dataset.

---

## Screenshots

![Static dashboard — executive overview](docs/screenshots/dashboard_overview.jpeg)

![Static dashboard — segments and risk](docs/screenshots/dashboard_segments.jpeg)

![Static dashboard — model lift](docs/screenshots/dashboard_risk.jpeg)

![Streamlit dashboard — executive overview](docs/screenshots/streamlit_executive.jpeg)

![Streamlit dashboard — churn drivers](docs/screenshots/streamlit_churn_drivers.jpeg)

![Automated EDA profile](docs/screenshots/eda_profile_overview.jpeg)

![Numeric distributions in the EDA profile](docs/screenshots/eda_profile_numeric.jpeg)

![Data quality report on raw data](docs/screenshots/data_quality_raw.jpeg)

---

## Coverage of AML001 units

| Unit | Topic | Evidence in this repo |
|---|---|---|
| 1 · Sessions 1–12 | acquisition, cleaning, profiling | notebook 01, `clean.py`, `validate.py`, `conf/schema.yaml`, raw/clean quality HTML |
| 2 · Sessions 13–24 | visualization, storytelling, dashboards | notebook 02, `eda.py`, Streamlit app, static HTML dashboard |
| 3 · Sessions 25–35 | feature engineering, text, leakage, scaling | notebook 03, `features/`, `warehouse.py`, `scale_demo.py` |
| 4 · Sessions 36–45 | modelling, evaluation, pipelines, MLOps | notebook 04–05, `pipelines.py`, `train.py`, MLflow, registry, manifests, model card |

---

## Reproducibility notes

- `uv.lock` pins all 160 development dependencies; Python 3.12.16 was used.
- All randomness derives from `project.seed: 42` in `conf/config.yaml` via
  `numpy.random.default_rng(seed)`.
- Manifests record row counts, dtypes, SHA-256 hashes, git commit and Python version for each
  stage; `novacart.versioning.diff_manifests` shows what changed between stages.
- The generator writes `_ground_truth.csv` for local verification only. It is **git-ignored** and
  never read by the feature or training code.
- Dask is included as a scaling demonstration. On a 76k-row CSV it is honestly *slower* than
  pandas; the notebook shows the lazy API, partition bounds and an equivalence check rather than
  claiming a speed-up that does not exist.

## Limitations and next steps

- The data is synthetic: relationships are deliberately learnable, so real-world performance
  would be lower and require drift monitoring.
- The model is a batch scoring pipeline. A production deployment would add a feature store, an
  API endpoint for single predictions, scheduled retraining and consent-aware retention policies.
- Fairness slices are reported by acquisition channel only; a real deployment would need a wider
  protected-attribute audit and legal review.

**Repository:** <https://github.com/ayushkindo/novacart-churn-intelligence>
