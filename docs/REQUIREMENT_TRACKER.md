# Requirement Tracker & Final AAT Requirement Checklist

All pipeline steps have been executed on **verified real Indian aviation and meteorological data** (`n = 2,633` DGCA airport-airline-month observations across 10 major airports, 11 airlines, `2019-01` to `2026-09`).

## Requirement Implementation Map

| Section | Requirement | Code | Notebook | Output (`reports/` or `artifacts/`) | Status |
|---|---|---|---|---|---|
| 1–2 | Problem framing & Geographical scope (36 States/UTs, 5 coverage classes) | `src/preprocessing/airports.py`, `docs/PROBLEM_STATEMENT.md` | 01 | `state_coverage.csv`, `airport_coverage.parquet`, `eda_state_coverage.png`, `map_airport_coverage.html` | COMPLETED (Plotly map used instead of geopandas choropleth) |
| 3 | Data collection (DGCA PDFs, HF schedules, Sansad/DGCA delay reasons, AAI/DGCA traffic, Open-Meteo & NASA POWER weather) | `src/data_collection/`, `scripts/extract_dgca_pdfs.py` | 01 | `data/raw/provenance.jsonl`, `data/raw/dgca_pdfs/*.pdf` (92 PDFs), `dgca_monthly_otp.csv`, `delay_reasons_sansad_2021_2023.csv` | COMPLETED (Source F flight-level `ARR_DELAY_MINUTES` unavailable publicly; documented) |
| 4 | Mandatory data-quality audit & decisions | `src/preprocessing/audit.py` | 01 | `data_quality_decisions.csv`, `audit_columns_*.csv`, `audit_*_summary_*.csv`, `missing_*` figs | COMPLETED |
| 5 | Reproducible preprocessing & tables A–D | `src/preprocessing/clean.py`, `pipeline.py`, `src/feature_engineering/build.py` | 02 | `cleaning_log.csv`, 7 Parquet tables in `data/processed/` | COMPLETED |
| 6 | Target (`otp_pct`, `delay_rate_pct`) & leak-free features | `src/feature_engineering/build.py`, `tests/test_pipeline.py` | 02 | `airport_airline_month.parquet` | COMPLETED |
| 7–8 | Problem identification & Dataset selection | `docs/PROBLEM_STATEMENT.md`, `src/evaluation/report.py` | 01 | `final_report.md` Sections 4 & 6 | COMPLETED |
| 9 | Comprehensive EDA (stats + 18+ charts + delay reasons) | `src/visualization/eda.py` | 03 | `descriptive_numeric.csv`, `eda_*.png`, `figure_interpretations.csv` | COMPLETED |
| 10 | Simple Linear Regression | `src/statistical_models/ols.py`, `phase1.py` | 04 | `simple_regression_coefficients.csv`, `simple_regression_fit.png` | COMPLETED |
| 11 | Multiple Linear Regression (+ HC3, cluster SE, airport FE) | `ols.py`, `phase1.py` | 05 | `multiple_regression_*.csv`, `phase1_results.json` | COMPLETED |
| 12 | Assumption testing (RESET, JB/SW, BP/White, DW/ACF, VIF, Cook's D, CCPR) | `src/assumption_testing/diagnostics.py` | 06 | `assumptions_multiple.csv`, `vif.csv`, `influential_observations.csv`, diagnostic figs | COMPLETED |
| 13 | Estimator validation (`TimeSeriesSplit` CV + 1000-rep cluster bootstrap) | `src/validation/estimators.py` | 07 | `cv_fold_metrics.csv`, `cv_coefficient_stability.csv`, `bootstrap_coefficients.csv`, `bootstrap_multiple.png` | COMPLETED |
| 14 | Phase 1 Results | `src/statistical_models/phase1.py` | 04–07 | `reports/phase1/phase1_summary.md`, `phase1_results.json` | COMPLETED |
| 15 | Feature selection (all 7 methods, train-only) | `src/feature_selection/selectors.py`, `phase2.py` | 08 | `feature_scores.csv`, `feature_selection_matrix.csv` | COMPLETED |
| 16 | Ridge & LASSO regularization + CV alpha tuning | `src/machine_learning/models.py` | 09 | `ols_ridge_lasso_coefficients.csv`, `ridge_lasso_paths.png`, `ridge_alpha_vs_rmse.png` | COMPLETED |
| 17 | ML Models (RF, Gradient Boosting, HistGradientBoosting) | `src/machine_learning/models.py`, `phase2.py` | 10 | `phase2_results.json`, `final_model.joblib` | COMPLETED |
| 18–20 | Evaluation, Comparative analysis & Final model selection | `src/evaluation/metrics.py`, `phase2.py` | 11 | `model_comparison.csv`, `model_comparison_rmse.png`, `eval_*.png`, `test_predictions.csv` | COMPLETED |
| 21 | Real-world interpretation | `src/evaluation/report.py` | 12 | `final_report.md` Section 23 | COMPLETED |
| 22 | Interactive Streamlit dashboard (11 tabs, 6 filters, live Predict tab) | `dashboard/app.py` | - | Live Streamlit app | COMPLETED |
| 23–24 | Project structure, 27-section report & PPTX | `src/evaluation/report.py` | 01–12 | `reports/final_report/final_report.md`, `presentation.pptx` | COMPLETED |
| 25–26 | Technical requirements, unit tests & verification | `tests/test_pipeline.py` | - | `pytest` full suite | COMPLETED |

## Final AAT Requirement Checklist

- **Phase 1 Statistical Modelling (Sections 7–14)**: **COMPLETED** — All descriptive stats, EDA figures (including Butterfly Effect reactionary-delay charts), Simple OLS, Multiple OLS (cluster-robust + HC3 + airport FE), 6 regression assumption suites + CCPR plots, `TimeSeriesSplit` CV, and 1,000-replicate airport-cluster bootstrap executed on 2,633 real DGCA records.
- **Phase 2 Predictive Modelling & Comparison (Sections 15–21)**: **COMPLETED** — All 7 feature selectors (train-only), Ridge/LASSO with chronological CV, Random Forest / Gradient Boosting / HistGradientBoosting pipelines, identical chronological hold-out evaluation (`n = 665`), naive persistence benchmark, and real-world aviation interpretation completed.
- **Flight-Level `ARR_DELAY_MINUTES` (Section 3 Source F)**: **NOT COMPLETED (Expected Scope Boundary)** — No verified, non-fabricated public Indian flight-level actual arrival delay dataset exists without restricted commercial feeds; per project rules, no synthetic flight delays were fabricated and the nationwide airport × airline × month DGCA panel (`otp_pct`) is maintained as the primary verified dataset.
- **State Choropleth via `geopandas` (Section 9 #14)**: **PARTIALLY COMPLETED** — Implemented a full 36-state/UT horizontal coverage chart (`eda_state_coverage.png`), `state_coverage.csv`, and an interactive Plotly India airport geo-scatter map (`map_airport_coverage.html`) instead of a `geopandas` polygon shapefile choropleth.
