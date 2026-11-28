# The Butterfly Effect of Flight Delays - India
Statistical Modelling AAT: Phase 1 (regression, assumptions, estimator validation) and Phase 2 (feature selection, Ridge/LASSO, Random Forest, Gradient Boosting).
Target: `otp_pct` (OTP_PERCENTAGE) at airport x airline x month level.

## What this project does NOT contain
**No real data and no results.** Raw data must be downloaded or extracted on your machine, and the pipeline then produces every number. Nothing is fabricated: if required data is missing the scripts stop with an explanation.

## 1. Install (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Python 3.10+ recommended.

## 2. Get the data
| Source | How |
|---|---|
| Airport reference (OurAirports), schedules (Hugging Face), weather (Open-Meteo) | automatic: `python scripts/download_data.py` (needs internet; weather is ~100 small requests, cached) |
| **DGCA monthly OTP / cancellations** (the target variable) | manual: save PDFs in `data/raw/dgca_pdfs/`, run `python scripts/extract_dgca_pdfs.py`, then enter verified values into the template in `docs/DATA_TEMPLATE.md` -> `data/raw/dgca_extracted/*.csv` |
| Airport traffic (dataful.in, AAI/DGCA) | manual download -> `data/raw/manual/airport_traffic_*.csv` |
| Delay reasons (dataful.in/19650) | manual download -> `data/raw/manual/delay_reasons_*.csv` (annual; analysed separately) |

Unverified items to check on first run: the Hugging Face file layout, the Open-Meteo daily variable names (`config.yaml`), and the DGCA table layouts.

## 3. Run
```
python scripts/audit_data.py        # audit + build processed tables
python scripts/run_phase1.py
python scripts/run_phase2.py
python scripts/generate_report.py   # Markdown report + PPTX, built only from saved outputs
streamlit run dashboard/app.py
python -m pytest tests
```
or `python scripts/run_all.py`. Notebooks in `notebooks/` display the saved outputs.

## Design decisions (useful for the viva)
- **Phase 1 is explanatory**: contemporaneous traffic, cancellations and weather are allowed; inference is cluster-robust by airport; airport fixed effects are an extension.
- **Phase 2 is predictive**: only lagged OTP/traffic/cancellations, prior-year same-month weather climatology, and schedule features. Train = earlier months, test = latest 20% of months; all CV uses `TimeSeriesSplit`. Preprocessing lives inside pipelines.
- **Final model rule**: simplest model whose test RMSE is within 5% of the best, and it is compared against a naive "last month's OTP" baseline. Highest R-squared alone is not the criterion.
- Seasons (IMD): winter Dec-Feb, summer/pre-monsoon Mar-May, monsoon Jun-Sep, post-monsoon Oct-Nov.
- Outliers are flagged, never deleted. Every cleaning step is logged in `reports/tables/cleaning_log.csv`.

## Status of this code
Written without access to your data or the internet. Tested only on synthetic fixtures (in `tests/`, never saved to `data/`): the data-handling, lag/leakage logic, feature selection, Ridge/LASSO, ensembles and model comparison ran end to end there. The statsmodels parts (OLS, assumption tests) and the patsy-based bootstrap could not be executed in my environment, so expect to fix small API or column-name issues on first run. See `docs/REQUIREMENT_TRACKER.md`.
