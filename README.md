# AntBox — Customer Retention Intelligence Dashboard (v2.0)

**Customer Churn Prediction, Policy Optimization & Model Reliability**

A focused, deployment-ready **Streamlit** decision-support application built on the **Online Retail II** dataset (`2009-12-01` to `2011-12-09`). It translates calibrated churn predictions and next-quarter spend forecasts into economically interpretable retention decisions across **exactly four navigation sections**.

> **Deployment-ready architecture:** All expensive model training, calibration, bootstrap prep, drift analysis, segment audits, spend forecasting, and exact LinearSHAP attributions are precomputed offline into compact CSV/JSON artifacts (`~1.54 MB` total in `outputs/`). The live app runs quickly on **Streamlit Community Cloud** without requiring the 45 MB raw Excel file or the 75 MB cleaned transactions file at runtime.

---

## Application sections (4 pages)

1. **Executive Overview** — Dataset summary, verified Logistic Regression vs. Recency Baseline performance, 365d/90d churn definition, and business objective.
2. **Retention Policy Simulator** — Live sidebar controls (`Campaign budget (£)`, `Offer cost (£)`, `Profit margin (%)`, `Retention save rate (%)`, and value basis), comparing **Policy A (Heuristic)**, **Policy B (Churn Only)**, and **Policy C (Expected Value)** with expected vs. retrospective simulated profit, spend-vs-budget, expected saves, reproducible bootstrap 95% confidence intervals (`n=1,000`, `seed=42`), and a save-rate × margin break-even heatmap.
3. **Customer Decision Explorer** — Search/select any actual June 2011 evaluation customer (`4,338` total) to inspect risk profile, `TARGET` / `SKIP` economic recommendation under the active budget, expected retention value, predicted next-90-day spend with 90% prediction intervals, and individual exact LinearSHAP explanations.
4. **Model Reliability & Explainability** — 30-bin probability calibration (Raw vs. Platt vs. Isotonic fitted strictly on March 2011 OOF), in-time 5-fold CV vs. out-of-time test validation, temporal drift (**PSI & KS** for `Q4 2010 vs Q1–Q3 2010` and `June 2011 vs March 2011`), 3 segment audits (`Wholesale vs Retail`, `Single-purchase vs Repeat`, `UK vs International`), retained-customer spend forecasting + Wholesale Q1 intervals, and global SHAP beeswarm & importance plots.

---

## Architecture & workflow diagram

```mermaid
flowchart TD
    A["Raw Data<br/>data/online_retail_II.xlsx<br/>(1,067,371 rows)"] --> B["src/data_cleaning.py"]
    A --> C["src/backtesting.py"]

    B --> B1["outputs/clean_transactions.csv<br/>(779,425 rows · gitignored)"]
    B --> B2["outputs/customer_data.csv<br/>(5,878 customers)"]
    B --> B3["outputs/data_quality_report.csv"]

    C --> C1["outputs/backtest_1.csv<br/>2011-03-01 (Train · 4,276)"]
    C --> C2["outputs/backtest_2.csv<br/>2011-06-01 (Test · 4,338)"]
    C1 & C2 --> T["tests/test_no_leakage.py"]

    C1 & C2 --> D["src/model_training.py<br/>(Logistic Regression vs Baseline)"]
    D --> D1["outputs/model_metrics.csv"]
    D --> D2["outputs/predictions.csv"]
    D --> D3["outputs/calibration.png"]

    D2 & B1 --> E["src/retention_strategy.py<br/>(Policy A / B / C Benchmark)"]
    E --> E1["outputs/retention_results.csv"]
    E --> E2["outputs/targets_*.csv"]

    B1 & C1 & C2 & D1 & D2 & B3 & E1 --> P["src/precompute_dashboard.py<br/>(Offline · Calibration, LinearSHAP,<br/>Ridge Spend Model, PSI/KS, Segments)"]
    P --> P1["outputs/eval_customers.csv (1.51 MB)"]
    P --> P2["outputs/calibration_bins.csv"]
    P --> P3["outputs/drift_report.csv & drift_distributions.csv"]
    P --> P4["outputs/segment_audit.csv"]
    P --> P5["outputs/dashboard_summary.json"]

    P1 & P2 & P3 & P4 & P5 --> APP["app/app.py + app/analytics.py + app/charts.py<br/>(.streamlit/config.toml)"]

    APP --> V1["1. Executive Overview"]
    APP --> V2["2. Retention Policy Simulator"]
    APP --> V3["3. Customer Decision Explorer"]
    APP --> V4["4. Model Reliability & Explainability"]
```

---

## Project structure

```text
antbox-customer-retention/
├── .streamlit/
│   └── config.toml                 # Minimal dual light/dark BI theme
├── app/
│   ├── app.py                      # 4-page Streamlit dashboard
│   ├── analytics.py                # Live policy engine, bootstrap CIs, heatmap & decisions
│   └── charts.py                   # Apache ECharts 6.1 specs & SHAP beeswarm figure
├── data/
│   └── online_retail_II.xlsx       # Raw dataset (gitignored; offline pipeline only)
├── outputs/
│   ├── eval_customers.csv          # Precomputed evaluation cohort + spend PIs + LinearSHAP
│   ├── calibration_bins.csv        # 30-bin calibration table (Raw / Platt / Isotonic)
│   ├── drift_report.csv            # PSI & KS drift results
│   ├── drift_distributions.csv     # Precomputed empirical distribution bins
│   ├── segment_audit.csv           # 3 required segment audits (each sums to 4,338)
│   ├── dashboard_summary.json      # Dataset metadata, metrics, validation & spend summary
│   ├── model_metrics.csv           # Preserved pipeline metrics
│   ├── predictions.csv             # Preserved June 2011 predictions
│   ├── retention_results.csv       # Preserved Policy A/B/C baseline benchmark
│   ├── calibration.png             # Preserved static calibration plot
│   ├── backtest_1.csv              # March 2011 training snapshot
│   ├── backtest_2.csv              # June 2011 out-of-time evaluation snapshot
│   ├── backtest_data.csv           # Combined snapshots (8,614 rows)
│   ├── customer_data.csv           # Full-dataset customer summary
│   ├── data_quality_report.csv     # Data cleaning metrics
│   ├── targets_*.csv               # Preserved policy target lists
│   └── clean_transactions.csv      # Cleaned transactions (gitignored; offline pipeline only)
├── src/
│   ├── data_cleaning.py            # Preserved cleaning pipeline
│   ├── backtesting.py              # Preserved rolling cutoff builder
│   ├── model_training.py           # Preserved Logistic Regression trainer
│   ├── retention_strategy.py       # Preserved policy simulator
│   └── precompute_dashboard.py     # Generates lightweight v2.0 dashboard artifacts
├── tests/
│   └── test_no_leakage.py          # Chronological leakage verification
├── requirements.txt                # Minimal Streamlit Community Cloud dependencies
├── .gitignore
└── README.md
```

---

## Verified results (actual project data)

### Dataset summary (Online Retail II)
- **Total cleaned transactions:** `779,425` (from `1,067,371` raw rows)
- **Unique customers:** `5,878` (`59` wholesale candidates flagged at 99th percentile quantity)
- **Total revenue:** `£17,374,804.27`
- **Duplicate transactions removed:** `26,124`
- **Data coverage:** `2009-12-01` to `2011-12-09` (December 2009 – December 2011, 41 countries)

### Churn definition & chronological split
- **Observation window:** `365` days prior to cutoff.
- **Prediction window:** `90` days after cutoff.
- **Churn (`1`):** No qualifying uncancelled positive purchase during the 90-day prediction window.
- **March 2011 (Train):** `4,276` customers (`63.21%` churn) · **June 2011 (Out-of-time test):** `4,338` customers (`63.42%` churn); `3,928` customers appear in both snapshots.

### Model performance & validation
| Evaluation | ROC-AUC | PR-AUC | Brier Score | ECE (30-bin) |
|---|---:|---:|---:|---:|
| In-time 5-fold CV (March 2011) | 0.7827 | 0.8293 | 0.1732 | 0.0255 |
| **Out-of-time test (June 2011) — Raw LR** | **0.7945** | **0.8475** | **0.1705** | **0.0315** |
| Platt Calibrated *(fit on Train OOF)* | 0.7945 | 0.8475 | 0.1705 | 0.0315 |
| Isotonic Calibrated *(fit on Train OOF)* | 0.7934 | 0.8398 | 0.1713 | 0.0290 |
| Recency Baseline (June 2011) | 0.7421 | 0.8057 | 0.2291 | 0.1824 |

*Exact LinearSHAP additivity verified against `outputs/predictions.csv`: `max_prob_diff = 0.00e+00`, `max SHAP additivity error = 2.22e-16`.*

### Retention policy benchmark (defaults: £13,005 budget, £15 offer, 30% margin, 25% save rate)
| Policy | Targeted | Spend | Expected Saves | Expected Net Profit | Simulated Net Profit (retro.) |
|---|---:|---:|---:|---:|---:|
| **Policy A** — Heuristic (`last90_spend`) | 867 | £13,005.00 | 70.4 | £8,341.85 | £5,129.99 |
| **Policy B** — Churn Only (`ml_probability`) | 867 | £13,005.00 | 191.8 | -£12,818.01 | -£12,808.89 |
| **Policy C** — Expected Value (`EV > 0`) | **746** | **£11,190.00** | 94.8 | **£10,993.85** *(95% CI: £9,712 – £12,592)* | **£8,777.50** *(95% CI: £5,473 – £12,930)* |

### Retained-customer next-90-day spend model
- **Model:** `Ridge(alpha=5.0)` on `log1p`-transformed pre-cutoff RFM + `last90_spend` + wholesale indicator (`train n = 1,573`, `test n = 1,587`, `churn == 0`).
- **Out-of-time metrics:** `Log-R² = 0.5251`, `MAE = £562.09`, `RMSE = £2,369.31`.
- **90% prediction intervals (segment-specific 5th–95th pct OOF residuals):** `88.6%` overall coverage (`Retail 88.5%`, `Wholesale 91.4%`; Wholesale Q1 OOF coverage `88.2%`, Q1 2011 wholesale revenue `£489,106.85`).

### Segment audit summary (June 2011, each pair sums to 4,338)
- **Wholesale vs. Retail:** Retail (`n=4,294`, churn `63.9%`, AUC `0.7916`) · Wholesale (`n=44`, churn `20.5%`, AUC `0.9079` — small sample, interpret cautiously)
- **Single-purchase vs. Repeat:** Repeat (`n=2,790`, churn `51.7%`, AUC `0.7670`) · Single-purchase (`n=1,548`, churn `84.5%`, AUC `0.6447`)
- **UK vs. International:** UK (`n=3,969`, churn `63.9%`, AUC `0.7936`) · International (`n=369`, churn `57.7%`, AUC `0.8014`)

---

## Running locally

### Quick launch (uses precomputed `outputs/`)
```powershell
git clone https://github.com/<your-username>/<your-repo>.git
cd antbox-customer-retention
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/app.py
```

### Re-running the full offline pipeline (optional)
Place `online_retail_II.xlsx` inside `data/` and run:
```powershell
python src/data_cleaning.py
python src/backtesting.py
python src/model_training.py
python src/retention_strategy.py
python src/precompute_dashboard.py
python tests/test_no_leakage.py
```

---

## Deploying to Streamlit Community Cloud

1. Push the repository to GitHub (`.gitignore` already excludes `venv/`, `data/online_retail_II.xlsx`, and `outputs/clean_transactions.csv`).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your GitHub repository, branch `main`, and main file path: **`app/app.py`**.
4. Click **Deploy**. The app installs only `requirements.txt` and loads from the committed precomputed files in `outputs/`.

---

## Key limitations & disclosures

- **Exact LinearSHAP without `shap` package:** Closed-form interventional LinearSHAP matches `shap.LinearExplainer` to machine precision (`2.22e-16`) for standardized Logistic Regression while avoiding heavy `numba`/`llvmlite` build dependencies on Streamlit Cloud.
- **Expected vs. realized separation:** Expected profit and save rate use predicted probabilities at decision time; simulated profit/save rate use actual future churn labels strictly for retrospective evaluation.
- **Statistical drift ≠ model failure:** Holiday seasonality produces moderate drift in `Q4 2010 vs Q1–Q3 2010` (`frequency PSI = 0.1521`, `total_qty PSI = 0.1089`) and recency shifts between March and June 2011 (`PSI = 0.3753`), while out-of-time ROC-AUC (`0.7945`) remained above in-time CV (`0.7827`).
- **Wholesale sample size:** Only `44` wholesale accounts (`9` churned) appear in the June 2011 evaluation window, so wholesale metrics and intervals carry higher sampling uncertainty.
- **Cancellation matching difference:** `src/backtesting.py` removes original invoices paired with `C*` cancellations inside each window; `src/data_cleaning.py` drops `C*` rows directly and parses dates with `dayfirst=True`.
- **Currency formatting:** Raw Online Retail II prices carry no currency symbol; this v2.0 dashboard displays amounts in GBP (`£`) consistent with the UK retail source.
