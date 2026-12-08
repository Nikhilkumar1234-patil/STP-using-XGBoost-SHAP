# STP AI Monitor – XGBoost Intelligent Sensor Diagnosis & Recommendation System

An independent, production-oriented Machine Learning and Explainable AI (XAI) decision-support application for **Sewage Treatment Plant (STP)** monitoring, sensor fault diagnostics, root-cause explanation, corrective-action recommendation, and water-quality forecasting powered by **XGBoost**, **SHAP**, **Plotly**, **Streamlit**, and **SQLite**.

> **Project Independence:** This project lives entirely inside `stp-xgboost-ai-monitor/` and is completely independent of any existing Isolation Forest project. Original source datasets are preserved unaltered.

---

## 1. Problem Statement

Conventional STP monitoring tools often produce only a binary alert or an opaque anomaly score (`"Anomaly detected"`). Plant operators need an intelligent diagnostic assistant that answers three operational questions for every abnormal event:

1. **WHAT IS WRONG?** — Identify the affected STP, abnormal parameter(s), or suspicious sensor behavior, and distinguish sensor faults, process abnormalities, and data-quality errors.
2. **WHY IS IT HAPPENING?** — Quantify deviation from historical facility baselines, identify onset timing and concurrent parameter shifts, surface SHAP feature attributions, and assess candidate root causes using available evidence.
3. **WHAT SHOULD BE DONE?** — Recommend prioritized, treatment-process-aware investigations, corrective actions, verification measurements, and follow-up monitoring under strict operator approval.

---

## 2. Core Objectives

- **Objective 1 – Detection:** Detect abnormal water-quality readings and sensor-health anomalies (spikes, drops, drift, stuck/flatline sensors, volatility/noise, out-of-range values, missing/intermittent data, and cross-parameter inconsistencies) using rule-based diagnostics + `XGBClassifier`.
- **Objective 2 – Explanation:** Combine **SHAP (`TreeExplainer`)** with an evidence-based **Root-Cause Analysis (RCA)** engine across 15 candidate failure domains, separating supported causes from unsupported or unassessable causes.
- **Objective 3 – Recommendation:** Deliver prioritized (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) corrective workflows adapted to each facility's treatment process, tracked end-to-end in SQLite with **evidence-verified resolution** (issues cannot be marked `Resolved` without normal subsequent readings or verified reference measurements).

---

## 3. Dataset Description (`Bangalore.xlsx`)

Programmatic inspection of `Bangalore.xlsx` establishes:

- **Worksheets:** `Sheet1` (1,382 rows × 82 columns), `Sheet2` (empty), `Sheet3` (empty).
- **Date Range:** `2019-11-01` to `2023-08-13` (continuous daily observations).
- **Dynamic Multi-STP Support:** The workbook currently contains **9 named STPs** and is designed to dynamically discover **any number of STPs** (including all **31 planned STPs** when a complete dataset is uploaded, without ever hardcoding 9 or 31).

### 3.1 General Dataset Parameters

1. `S.NO`
2. `State`
3. `City/Town`
4. `Sewage Generation (Million Liters per Day)` (e.g., `"1,440 MLD"`)
5. `Installed Capacity (Million Liters per Day)` (e.g., `"721 MLD"`)
6. `Operational Capacity` (e.g., `"600 MLD"`)
7. `Temperature (Avg)`
8. `Max Temperature`
9. `Min Temperature`
10. `Date`

### 3.2 Per-STP Water-Quality & Facility Parameters

For every discovered STP:

1. `avg_COD` (mg/L)
2. `avg_BOD` (mg/L)
3. `avg_pH` (pH units)
4. `avg_TSS` (mg/L)
5. `avg_Ammonical_Nitrogen` (mg/L)
6. `avg_Total_Nitrogen` (mg/L)
7. `Installed_Capacity_MLD` (MLD)
8. `Treatment Facility` (treatment technology string)

The column normalizer (`preprocessing/column_mapping.py`) handles inconsistent spacing, newlines (`\n`), underscore padding, and case variations (e.g. `avg_Ph` vs `avg_pH`) while preserving a full mapping back to original column headers.

### 3.3 Discovered STP Facilities in `Bangalore.xlsx`

| STP Name | Installed Capacity (MLD) | Treatment Facility |
|---|---:|---|
| Nagasandra | 20.0 | Secondary -Extended aeration |
| Madiwala | 4.0 | Secondary: UASB + oxidation ponds+ constructed wetlands |
| Hebbal | 60.0 | Secondary: Activated sludge process |
| Yelahanka | 10.0 | Activated sludge process +filtration+chlorination(Tertiary) |
| Jakkur | 10.0 | Secondary – UASB +Extended aeration |
| Rajacanal | 40.0 | Secondary- Extended aeration |
| K.R. Puram | 20.0 | Secondary – UASB +Extended aeration |
| Cubbon Park | 1.5 | Membrane |
| Lalbagh | 1.5 | Extended Aeration + Plate Settlers + UV disinfection |

---

## 4. Machine Learning & Diagnostic Methodology

### 4.1 Feature Engineering (Zero Future Leakage)

`preprocessing/feature_engineering.py` computes strictly causal per-STP features sorted chronologically:
- Current values of all 6 water-quality parameters
- Lag features (`1d`, `2d`, `3d`, `7d`)
- Prior rolling means and standard deviations (`7d`, `14d`, `30d`, computed with `.shift(1)` so the current row never leaks into its own baseline)
- Deviations & Z-scores from prior baselines, `1d` differences, and percentage changes
- Cross-parameter physical ratios & discrepancies (`BOD/COD`, `NH4-N/TN`, `NH4-N - TN`, `COD/TSS`)
- Facility capacity, meteorological temperature (`avg`, `max`, `min`, `range`), seasonal sine/cosine encoding, and STP/treatment encodings

### 4.2 XGBoost Anomaly Classifier (`XGBClassifier`) & Label Modes

Default initial hyperparameters:
- `n_estimators=300`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=3`, `reg_alpha=0.1`, `reg_lambda=1.0`, `objective="binary:logistic"`, `eval_metric="logloss"`, `random_state=42`, tuned on chronological validation data.

Two transparent training modes:
- **Mode A (Verified Supervised Training):** When expert-verified anomaly labels (`date`, `stp_name`, `is_anomaly`) are uploaded or present, trains and evaluates against verified ground truth.
- **Mode B (Provisional Label Training):** When verified labels are unavailable (as in `Bangalore.xlsx`), derives transparent provisional labels from configurable engineering rules, physical bounds, cross-parameter violations (e.g., `NH4-N > TN`), and historical deviations. All outputs explicitly disclose that provisional labels are **not** verified ground truth.

### 4.3 Sensor-Health Diagnostics (10 Checks)

`detection/sensor_health.py` evaluates:
1. Spike detection
2. Drop detection
3. Drift detection
4. Stuck sensor detection
5. Flatline detection
6. Noise / volatility detection
7. Out-of-range detection (configurable screening bounds, explicitly not statutory standards)
8. Missing-data detection
9. Intermittent sensor detection
10. Cross-parameter inconsistency (`NH4-N > TN`, `BOD > COD`)

Checks requiring sub-daily high-frequency telemetry (such as electrical noise or sub-daily intermittency) are explicitly marked **`LIMITED`** when analyzing daily-average datasets.

### 4.4 Explainable AI (SHAP) & Root-Cause Analysis

- **SHAP (`explainability/shap_analysis.py`):** Global feature importance, parameter-group contribution aggregation, summary strip distribution, and per-observation local waterfall charts. Note: SHAP reflects statistical attribution in XGBoost, not proven physical causation.
- **Root-Cause Engine (`explainability/root_cause_analysis.py`):** Evaluates 15 candidate causes (calibration, fouling, ageing, electrical/comms interference, sampling error, influent shift, hydraulic overload, operation change, aeration, biological instability, chemical dosing, sludge management, equipment malfunction, temperature variation, data/transmission error) as *Supported*, *Unsupported*, or *Impossible to assess*, listing exact missing telemetry.

### 4.5 Forecasting (`XGBRegressor`)

`models/xgboost_regressor.py` trains separate `XGBRegressor` models per `(STP, parameter)` with causal lag/rolling features and chronological 80/20 evaluation (RMSE, MAE, MAPE, R²), kept strictly separate from anomaly classification.

---

## 5. System Architecture

```text
stp-xgboost-ai-monitor/
├── app.py                        # 11-page Streamlit entry point
├── requirements.txt
├── README.md
├── config/                       # Settings, thresholds, recommendation knowledge base
├── data/
│   ├── raw/                      # Original Bangalore.xlsx & uploaded files (preserved)
│   └── processed/                # Cleaned canonical dataset, column map, quality report
├── preprocessing/                # Dynamic column mapping, Excel/CSV loader, cleaner, causal features
├── detection/                    # 10 sensor-health checks, historical baselines, anomaly taxonomy
├── models/                       # XGBoost classifier & regressor wrappers + saved_models/
├── training/                     # Chronological & group-CV evaluation, validation tuning, trainers
├── explainability/               # SHAP TreeExplainer + 15-cause RCA engine
├── recommendations/              # Diagnostic rules, operator safety guardrails, action engine
├── monitoring/                   # End-to-end diagnostic pipeline & alert sync
├── database/                     # SQLite schema & evidence-verified action tracking
├── reports/                      # PDF, multi-sheet Excel, and CSV report generators
├── dashboard/                    # 11 modular Streamlit + Plotly pages
└── tests/                        # Automated pytest suite (17+ verification areas)
```

---

## 6. 11-Page Interactive Dashboard

1. **Executive Overview:** KPI cards, Mode A/B status, facility-wise domain & severity charts, monthly timeline, STP inventory.
2. **Latest STP Monitoring:** Latest uploaded readings per STP (explicitly labeled non-live), 30-day baseline deltas, sensor health, next recommended action.
3. **Abnormal Sensor Detection:** Filterable abnormality register + 10-check sensor health matrix with granularity notes.
4. **Root-Cause Analysis:** Structured explanation, local SHAP waterfall, parameter-group attribution, historical trend, 15-cause evidence table, treatment-aware peer comparison.
5. **Corrective Recommendations:** Prioritized advisory actions adapted to STP technology, operator workflow form, and subsequent-reading resolution verification.
6. **Water Quality Analytics:** Multi-STP interactive trends, distributions, and cross-parameter scatter plots (`NH4-N vs TN`, `BOD vs COD`).
7. **XGBoost Model Performance:** Chronological holdout metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, FPR, FNR), confusion matrix, GroupKFold STP CV, global SHAP summary.
8. **Forecasting:** Per-STP, per-parameter `XGBRegressor` forecasting with adjustable horizon and validation metrics.
9. **Data Management:** Excel/CSV upload, worksheet inspector, dynamic STP discovery, column mapping viewer, data-quality report, verified-label upload & retraining.
10. **Alert & Action History:** Tracked alerts, operator audit trail, verification readings, and reopened alerts.
11. **Report Generation:** Downloadable PDF diagnostic reports, multi-sheet Excel workbooks, and CSV anomaly registers.

---

## 7. Installation & Execution (Windows Git Bash)

```bash
# 1. Navigate to the independent project folder
cd stp-xgboost-ai-monitor

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
source .venv/Scripts/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run automated tests
pytest tests -v

# 5. Launch the Streamlit dashboard
streamlit run app.py
```

---

## 8. Limitations & Future Scope

- **Daily Aggregates vs. Sub-Daily Telemetry:** `Bangalore.xlsx` contains daily facility averages; high-frequency sensor checks (electrical noise, sub-daily intermittency) are marked `LIMITED` until raw 1–15 minute SCADA feeds are connected.
- **Unlabeled Baseline Data:** Without expert-verified anomaly labels, Mode B relies on provisional engineering rules. Uploading verified incident labels enables true supervised Mode A evaluation.
- **Missing Operational Context:** Influent flow, DO, MLSS/SVI, chemical dosing, and equipment logs are absent in the current workbook; the RCA engine explicitly flags dependent causes as requiring field verification.
- **Future Scope:** Live OPC-UA/SCADA connector, automated ingestion of all 31 Bengaluru STPs, operator mobile sign-off, and feedback loop for active supervised retraining.
