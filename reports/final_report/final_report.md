# The Butterfly Effect of Flight Delays: A Nationwide Statistical and Predictive Analysis of Indian Aviation

## 1. Cover Page
- **Project Title**: The Butterfly Effect of Flight Delays: A Nationwide Statistical and Predictive Analysis of Indian Aviation
- **Course / Assessment**: Statistical Modelling AAT (Third-Year AI & ML Engineering)
- **Generated On**: 2026-11-28
- **Primary Analytical Granularity**: Airport × Airline × Month (`otp_pct`, On-Time Performance %)
- **Coverage**: 2,633 operational observations | 10 OTP airports | 11 airlines | 2019-01-01 to 2026-09-01

---

## 2. Abstract
Using 2,633 verified DGCA airport-airline-month observations (10 major Indian airports, 11 airlines, 2019-01-01 to 2026-09-01) integrated with AAI/DGCA airport passenger and movement traffic, Indian domestic flight schedules, and Open-Meteo / NASA POWER meteorological summaries, this study models domestic On-Time Performance (`otp_pct`). Phase 1 establishes classical Simple and Multiple OLS regression baselines with HC3 and airport-clustered standard errors, airport fixed effects, full assumption diagnostics, `TimeSeriesSplit` cross-validation, and 1,000-replicate airport-cluster bootstrap validation. Phase 2 evaluates 7 feature-selection methods strictly on training data, fits Ridge (L2), LASSO (L1), Random Forest, Gradient Boosting, and HistGradientBoosting pipelines on a chronological hold-out (1,869 train / 665 test rows), and compares every model against a naive persistence benchmark. The selected final model is **Simple Linear Regression** (Test RMSE = 11.766 pp, MAE = 8.231 pp, R² = 0.6721).

---

## 3. Introduction
India's domestic aviation network exhibits strong hub concentration around metro airports (Delhi, Mumbai, Bengaluru, Hyderabad, Chennai, Kolkata) alongside rapid regional expansion. Punctuality perturbations at major hubs cascade into downstream rotations—often termed the *Butterfly Effect* of airline operations—primarily captured in official DGCA reporting under **Reactionary delays**. This report builds a reproducible, assumption-verified statistical and predictive pipeline grounded exclusively in verifiable Indian government and meteorological records.

---

## 4. Problem Identification
# Problem identification

**Background.** India is among the world's fastest-growing domestic aviation markets. A small set of metro airports and a few carriers handle most traffic, so disruption in one place can ripple through the network.

**Why punctuality matters.** Delays cost passengers time and missed connections, raise airline costs (crew duty limits, aircraft rotations, compensation) and add congestion at already capacity-constrained airports. Weather (monsoon rain, winter fog) and ATC/airport constraints are recurring causes.

**Butterfly Effect.** A delay to an early-morning departure can push back the aircraft's later rotations (reactionary delay) and, at congested airports, affect other airlines' slots. This project studies that idea at *network level*: reactionary-delay shares (annual, airline-level) and persistence of airport-level OTP from one month to the next. Flight-to-flight causal propagation is **not** claimed, because flight-sequence data is not used. Associations found here are not proof of causation.

**Research gap.** Public Indian aviation statistics are mostly PDFs of aggregated tables; few studies combine OTP, traffic, schedules and weather in a statistical-modelling framework with proper diagnostics and time-aware validation.

**Problem statement.** How do airline operations, airport activity, weather, schedule patterns and operational disruptions relate to punctuality across Indian airports, and can statistical and ML models predict airport-level OTP out-of-sample?

**Objectives / questions / scope / limitations.** See section 1 of the project brief; limitations are in `LIMITATIONS.md`.

---

## 5. Research Objectives
1. Analyse flight punctuality (`otp_pct`) across observed Indian airports and airlines.
2. Identify geographical and seasonal (IMD winter, pre-monsoon, monsoon, post-monsoon) patterns in delays.
3. Quantify the contribution of different delay causes, especially reactionary delays, via separate annual and national monthly tables.
4. Investigate statistical relationships between airport traffic, weather conditions, cancellations, and punctuality.
5. Develop and interpret Simple and Multiple Linear Regression models (with robust and clustered standard errors).
6. Conduct formal regression assumption testing (linearity, normality, homoscedasticity, error independence, multicollinearity, influence).
7. Validate estimator stability via chronological cross-validation and cluster bootstrap resampling.
8. Compare 7 feature-selection methods, L1/L2 regularization (LASSO/Ridge), and non-linear tree ensembles on identical chronological hold-out rows.
9. Select the best-performing, most defensible model and translate findings into real-world operational insights.

---

## 6. Dataset Selection
| dataset | rows | columns | file_size_mb | column_names | duplicate_rows | date_min | date_max | n_airlines | n_airports | n_states | source | license | observation_level | potential_leakage | decision | decision_reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| airport_reference | 165 | 10 | 12.77 | ['airport_name', 'airport_iata', 'icao_code', 'city', 'state', 'region', 'latitude', 'longitude', 'airport_type', 'scheduled_service'] | 0 | nan | nan | nan | 165 | 36 | OurAirports (davidmegginson.github.io/ourairports-data) | Public domain | airport | nan | Accepted with limitations | Authoritative coordinates/codes; state derived from ISO region; not an official AAI list. |
| performance_dgca | 2633 | 11 | nan | ['year', 'month', 'airport_iata', 'airline', 'airline_raw', 'otp_pct', 'source_file', 'page', 'source_note', 'cancellation_rate_pct', 'date'] | 0 | 2019-01-01 00:00:00 | 2026-09-01 00:00:00 | 11 | 10 | nan | DGCA monthly reports (user-extracted, see source_file column) | Government of India open data (verify per file) | airport x airline x month | otp_pct and cancellation_rate_pct are contemporaneous with the target; only lagged values used for prediction. | Accepted | Verified provenance, adequate target coverage. |
| airport_traffic | 12130 | 3 | nan | ['date', 'airport_iata', 'airport_traffic'] | 0 | 2018-01-01 00:00:00 | 2026-08-01 00:00:00 | nan | 154 | nan | DGCA monthly citypair + AAI traffic reports (mkubicek/wireman27) | MIT / Open Data | airport x month | nan | Accepted with limitations | Predictor only; airport traffic covers 154 airports, OTP covers 10 metro/major airports. |
| weather_monthly | 8925 | 8 | nan | ['date', 'temp_mean_c', 'precip_mm', 'wind_max_kmh', 'humidity_pct', 'cloud_pct', 'rainy_days', 'airport_iata'] | 0 | 2018-01-01 00:00:00 | 2026-09-01 00:00:00 | nan | 85 | nan | Open-Meteo Archive API + NASA POWER MERRA-2 reanalysis | CC BY 4.0 / Public Domain (NASA) | airport x month | nan | Accepted with limitations | Gridded reanalysis at airport coordinates, not runway METAR; daily->monthly aggregation. |
| schedules_hf | 33616 | 17 | nan | ['airline', 'flight_number', 'origin', 'destination', 'days_of_week', 'scheduleddeparturetime', 'scheduledarrivaltime', 'timezone', 'validfrom', 'validto', 'lastupdated', 'origin_raw', 'destination_raw', 'days_per_week', 'dep_hour', 'valid_from', 'valid_to'] | 0 | nan | nan | 14 | 99 | nan | huggingface.co/datasets/Gokul99400/IndianDomesticAirlineDataset | Check dataset card | scheduled flight (route x airline) | nan | Accepted with limitations | Schedules only - never used as actual performance. |
| route_network | 3297 | 5 | nan | ['origin', 'destination', 'airline', 'weekly_frequency', 'n_flights'] | 0 | nan | nan | 14 | 99 | nan | Derived from HF IndianDomesticAirlineDataset schedules | Check dataset card | origin x destination x airline | nan | Accepted with limitations | Schedule-derived network frequency only. |
| airline_year_delay_reasons | 22 | 16 | nan | ['year', 'airline', 'total_departures', 'flights_on_time', 'flights_delayed', 'otp_pct_annual', 'passenger_baggage', 'ramp', 'technical', 'operational', 'reactionary', 'airport', 'weather', 'atc', 'misc', 'source'] | 0 | nan | nan | 8 | nan | nan | Rajya Sabha Unstarred Q192 (DGCA/MoCA Annexure-II, 2021-2023) | Government of India open parliamentary record | airline x year | nan | Accepted with limitations | Annual airline-level counts; analysed separately and never repeated onto monthly rows. |
| monthly_delay_reasons | 92 | 15 | nan | ['year', 'month', 'overall_cancellation_rate_pct', 'source_file', 'page', 'pax_pct', 'ramp_pct', 'tech_pct', 'ops_pct', 'reactionary_pct', 'airport_pct', 'weather_pct', 'atc_pct', 'misc_pct', 'date'] | 0 | 2019-01-01 00:00:00 | 2026-09-01 00:00:00 | nan | nan | nan | DGCA Monthly Domestic Air Traffic Reports (2019-2026) | Government of India open data | national x month | nan | Accepted with limitations | National monthly delay-reason shares (%); analysed separately from airport-airline OTP. |


Geographical coverage summary across all 36 Indian States and Union Territories:
| state | region | airports_in_reference | airports_with_performance | airports_with_schedules | airports_with_weather |
|---|---|---|---|---|---|
| Andaman and Nicobar Islands | Islands | 2 | 0 | 1 | 1 |
| Andhra Pradesh | South | 7 | 0 | 4 | 4 |
| Arunachal Pradesh | North-East | 6 | 0 | 2 | 1 |
| Assam | North-East | 7 | 1 | 7 | 3 |
| Bihar | East | 5 | 0 | 3 | 2 |
| Chandigarh | North | 1 | 0 | 1 | 1 |
| Chhattisgarh | Central | 4 | 0 | 2 | 3 |
| Dadra and Nagar Haveli and Daman and Diu | West | 2 | 0 | 1 | 2 |
| Delhi | North | 1 | 1 | 1 | 1 |
| Goa | West | 2 | 0 | 1 | 2 |
| Gujarat | West | 11 | 1 | 9 | 8 |
| Haryana | North | 1 | 0 | 0 | 0 |
| Himachal Pradesh | North | 3 | 0 | 3 | 0 |
| Jammu and Kashmir | North | 3 | 0 | 2 | 3 |
| Jharkhand | East | 3 | 0 | 1 | 1 |
| Karnataka | South | 10 | 1 | 7 | 5 |
| Kerala | South | 4 | 1 | 4 | 3 |
| Ladakh | North | 1 | 0 | 1 | 1 |
| Lakshadweep | Islands | 1 | 0 | 1 | 0 |
| Madhya Pradesh | Central | 9 | 0 | 4 | 7 |
| Maharashtra | West | 17 | 1 | 9 | 13 |
| Manipur | North-East | 1 | 0 | 1 | 1 |
| Meghalaya | North-East | 1 | 0 | 1 | 0 |
| Mizoram | North-East | 1 | 0 | 1 | 0 |
| Nagaland | North-East | 1 | 0 | 1 | 0 |
| Odisha | East | 5 | 0 | 2 | 1 |
| Puducherry | South | 1 | 0 | 1 | 0 |
| Punjab | North | 6 | 0 | 2 | 1 |
| Rajasthan | North | 7 | 0 | 6 | 3 |
| Sikkim | North-East | 1 | 0 | 1 | 1 |
| Tamil Nadu | South | 8 | 1 | 6 | 3 |
| Telangana | South | 4 | 1 | 1 | 1 |
| Tripura | North-East | 4 | 0 | 1 | 1 |
| Uttar Pradesh | North | 18 | 1 | 7 | 7 |
| Uttarakhand | North | 1 | 0 | 1 | 1 |
| West Bengal | East | 6 | 1 | 3 | 4 |

![State and UT data coverage across India](../figures/eda_state_coverage.png)

*Figure: State and UT data coverage across India*



---

## 7. Data Collection Methodology
1. **DGCA Monthly Domestic Air Traffic Reports (`dgca.gov.in`)**: Downloaded 92 official monthly PDF reports (2019-01 to 2026-09) directly from DGCA's public portal S3 archive; extracted airport × airline × month OTP, airline cancellation rates, and national monthly delay-reason percentages with file and page provenance.
2. **DGCA/AAI Airport Traffic (`mkubicek/india-aviation-stats` & `wireman27/aai-traffic-data`)**: Official DGCA citypair-derived monthly airport passengers/departures (2015–2026, 144 airports) and AAI aircraft movements (2014–2023).
3. **Rajya Sabha Unstarred Question No. 192 / DGCA Annexure-II (`sansad.in`)**: Official annual airline-wise delay reason counts (2021–2023) covering Passenger & Baggage, Ramp, Technical, Operational, Reactionary, Airport, Weather, ATC, and Misc.
4. **Flight Schedules (`Gokul99400/IndianDomesticAirlineDataset`)**: Scheduled domestic routes (33,734 rows) mapped to IATA codes solely for network frequency and peak-hour exposure (never treated as actual OTP).
5. **Meteorology (`Open-Meteo` & `NASA POWER`)**: Daily gridded reanalysis at OurAirports coordinates aggregated to monthly mean temperature, precipitation sum, max wind speed, humidity, cloud cover, and rainy days (>=2.5 mm).

---

## 8. Data Quality Assessment
Every dataset underwent structural auditing prior to modelling; no synthetic values or silent deletions were permitted.
![Missing-value percentage in DGCA performance table](../figures/missing_pct_performance_dgca.png)

*Figure: Missing-value percentage in DGCA performance table*


![Missingness pattern in DGCA performance table](../figures/missing_heatmap_performance_dgca.png)

*Figure: Missingness pattern in DGCA performance table*



---

## 9. Data Preprocessing
All cleaning operations are logged sequentially below. Observation levels were kept strictly separated: Table A (`airport_airline_month`), Table B (`airport_month_weather_traffic`), Table C (`route_network`), Table D (`airline_year_delay_reasons`), and national monthly delay reasons.
| step | dataset | rows_before | rows_after | rows_removed | detail |
|---|---|---|---|---|---|
| drop invalid rows (otp outside 0-100, bad date/airport) | performance | 2633 | 2633 | 0 | rejected rows saved to interim/rejected_performance_rows.csv |
| drop duplicate (date, airport, airline) | performance | 2633 | 2633 | 0 | nan |
| drop duplicate airport-month traffic rows | traffic | 12130 | 12130 | 0 | airport_traffic = passengers |
| drop exact duplicate schedule rows | schedules | 33734 | 33616 | 118 | nan |
| map schedule city names to IATA codes | schedules | 33616 | 33616 | 0 | 0 unmapped endpoints left NaN |
| flag valid_from > valid_to (kept, excluded from monthly expansion) | schedules | 33616 | 33616 | 0 | 0 inconsistent rows |


---

## 10. Exploratory Data Analysis (EDA)
### Descriptive Statistics
|  | mean | median | mode | std | variance | min | max | range | Q1 | Q3 | IQR | skewness | kurtosis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| year | 2023 | 2023 | 2026 | 2.303 | 5.304 | 2019 | 2026 | 7 | 2021 | 2025 | 4 | -0.144 | -1.202 |
| month | 6.231 | 6 | 2 | 3.379 | 11.42 | 1 | 12 | 11 | 3 | 9 | 6 | 0.08112 | -1.154 |
| otp_pct | 76.5 | 80.3 | 100 | 17.67 | 312.4 | 0 | 100 | 100 | 67.5 | 89.7 | 22.2 | -1.323 | 2.216 |
| page | 7.93 | 8 | 8 | 1.172 | 1.373 | 5 | 11 | 6 | 7 | 9 | 2 | 0.1237 | -0.2659 |
| cancellation_rate_pct | 1.617 | 0.61 | 0 | 2.738 | 7.499 | 0 | 22.18 | 22.18 | 0.22 | 1.88 | 1.66 | 3.991 | 20.4 |
| latitude | 19.48 | 19.09 | 19.09 | 5.694 | 32.43 | 10.15 | 28.56 | 18.4 | 13.2 | 23.08 | 9.879 | 0.4997 | -1.027 |
| longitude | 77.34 | 77.71 | 72.87 | 3.669 | 13.46 | 72.63 | 91.59 | 18.95 | 76.4 | 78.43 | 2.029 | 1.603 | 4.37 |
| airport_traffic | 2.389e+06 | 2.308e+06 | 2.53e+06 | 1.245e+06 | 1.551e+12 | 3.194e+04 | 5.272e+06 | 5.24e+06 | 1.433e+06 | 3.157e+06 | 1.724e+06 | 0.3106 | -0.7222 |
| temp_mean_c | 25.55 | 26.06 | 26.3 | 4.398 | 19.35 | 10.57 | 36.57 | 26 | 23.14 | 28.56 | 5.427 | -0.7664 | 0.9262 |
| precip_mm | 112.5 | 41.79 | 0 | 175.8 | 3.092e+04 | 0 | 1181 | 1181 | 4.4 | 152.8 | 148.4 | 2.983 | 11.37 |
| wind_max_kmh | 28.1 | 26.8 | 23.4 | 7.594 | 57.67 | 11.23 | 61.9 | 50.67 | 22.7 | 32.18 | 9.484 | 0.8396 | 1.116 |
| humidity_pct | 67.81 | 71.12 | 59.58 | 16.03 | 256.9 | 20.43 | 91.17 | 70.74 | 57.03 | 81.55 | 24.52 | -0.7158 | -0.3672 |
| cloud_pct | 48.2 | 41.48 | 27.71 | 28.25 | 798.3 | 0.2 | 99.13 | 98.93 | 23.27 | 77.65 | 54.38 | 0.2684 | -1.374 |
| rainy_days | 7.962 | 4 | 0 | 8.707 | 75.81 | 0 | 31 | 31 | 1 | 14 | 13 | 0.9921 | -0.117 |
| sched_weekly_departures | 1143 | 1040 | 1002 | 446.6 | 1.995e+05 | 410 | 2850 | 2440 | 914 | 1243 | 329 | 1.357 | 1.961 |
| peak_share | 0.459 | 0.4609 | 0.4531 | 0.03339 | 0.001115 | 0.3237 | 0.539 | 0.2152 | 0.4364 | 0.4756 | 0.03924 | -0.4591 | 1.488 |
| quarter | 2.409 | 2 | 1 | 1.094 | 1.198 | 1 | 4 | 3 | 1 | 3 | 2 | 0.09274 | -1.301 |
| monsoon_flag | 0.3502 | 0 | 0 | 0.4771 | 0.2276 | 0 | 1 | 1 | 0 | 1 | 1 | 0.6285 | -1.606 |
| winter_flag | 0.2484 | 0 | 0 | 0.4322 | 0.1868 | 0 | 1 | 1 | 0 | 0 | 0 | 1.165 | -0.6425 |
| month_sin | 0.02749 | 1.225e-16 | 0.5 | 0.7123 | 0.5074 | -1 | 1 | 2 | -0.5 | 0.866 | 1.366 | -0.07143 | -1.51 |
| month_cos | -0.03982 | -1.837e-16 | 0.5 | 0.7004 | 0.4906 | -1 | 1 | 2 | -0.866 | 0.5 | 1.366 | 0.07749 | -1.476 |
| weekend_days | 8.692 | 8 | 8 | 0.8088 | 0.6541 | 8 | 10 | 2 | 8 | 9 | 1 | 0.6167 | -1.202 |
| delay_rate_pct | 23.5 | 19.7 | 0 | 17.67 | 312.4 | 0 | 100 | 100 | 10.3 | 32.5 | 22.2 | 1.323 | 2.216 |
| otp_lag1 | 76.7 | 80.3 | 100 | 17.22 | 296.5 | 0 | 100 | 100 | 67.6 | 89.7 | 22.1 | -1.226 | 1.843 |
| otp_lag12 | 78.72 | 82.5 | 100 | 16.24 | 263.9 | 0 | 100 | 100 | 70.53 | 91 | 20.47 | -1.261 | 2.001 |
| airport_traffic_lag1 | 2.391e+06 | 2.318e+06 | 2.53e+06 | 1.247e+06 | 1.556e+12 | 3.194e+04 | 5.272e+06 | 5.24e+06 | 1.442e+06 | 3.157e+06 | 1.715e+06 | 0.3059 | -0.7277 |
| cancellation_rate_lag1 | 1.506 | 0.6 | 0 | 2.461 | 6.058 | 0 | 22.18 | 22.18 | 0.22 | 1.78 | 1.56 | 4.057 | 22.7 |
| precip_clim | 110.2 | 43.16 | 0 | 166.6 | 2.774e+04 | 0 | 911.2 | 911.2 | 9.094 | 144.5 | 135.4 | 2.65 | 7.518 |
| wind_clim | 29.42 | 27.87 | 26.6 | 6.439 | 41.47 | 18.95 | 48.75 | 29.8 | 24.65 | 34.09 | 9.446 | 0.7295 | -0.2737 |
| temp_clim | 25.33 | 25.61 | 32.96 | 4.372 | 19.11 | 12.02 | 34.52 | 22.51 | 22.87 | 28.53 | 5.661 | -0.7837 | 0.9974 |
| humidity_clim | 68.06 | 71.62 | 88.9 | 15.85 | 251.2 | 29.9 | 90.27 | 60.37 | 58.97 | 80.47 | 21.5 | -0.6974 | -0.5138 |


### Figure Interpretations
| figure | interpretation |
|---|---|
| eda_hist_otp.png | Mean 76.5%, median 80.3%, skewness -1.32. |
| eda_density_season.png | Compares the shape of the OTP distribution across Indian seasons. |
| eda_box_season.png | Mean OTP by season: monsoon 78.8%, post_monsoon 74.9%, summer_premonsoon 78.5%, winter 72.0% |
| eda_violin_airline.png | Airline-wise OTP spread. |
| eda_bar_airline.png | Highest: AirAsia India (86.0%); lowest: Alliance Air (63.5%). |
| eda_bar_airport.png | Airport-wise comparison; association with sample composition, not an operational ranking claim. |
| eda_line_monthly.png | Monthly trend; composition of observed airports can change over time. |
| eda_stacked_region_season.png | Stacked seasonal composition across Indian regions. |
| eda_corr_heatmap.png | Pairwise Pearson correlations (association only). |
| eda_pairplot.png | Visual check of linear vs non-linear relationships. |
| eda_scatter_predictor.png | Pearson r = -0.290 (p = 1.54e-51, n = 2590). |
| eda_outliers_otp.png | Outliers are flagged for review, not deleted. |
| eda_state_coverage.png | Shows all 36 Indian states/UTs and where OTP, schedule, and weather observations exist. |
| eda_delay_reasons_annual.png | Reactionary delays are the single largest delay category across airlines (overall 67.3%). |
| eda_delay_reasons_monthly.png | Mean monthly reactionary delay share is 64.7% (range 40%-74%). |


![Distribution of OTP (%)](../figures/eda_hist_otp.png)

*Figure: Distribution of OTP (%)*


![OTP density by IMD season](../figures/eda_density_season.png)

*Figure: OTP density by IMD season*


![OTP across Indian seasons](../figures/eda_box_season.png)

*Figure: OTP across Indian seasons*


![Airline OTP distribution](../figures/eda_violin_airline.png)

*Figure: Airline OTP distribution*


![Mean OTP by airline](../figures/eda_bar_airline.png)

*Figure: Mean OTP by airline*


![Airport-wise OTP comparison](../figures/eda_bar_airport.png)

*Figure: Airport-wise OTP comparison*


![Monthly mean OTP trend](../figures/eda_line_monthly.png)

*Figure: Monthly mean OTP trend*


![Regional and seasonal observation composition](../figures/eda_stacked_region_season.png)

*Figure: Regional and seasonal observation composition*


![Airline-wise annual delay-reason breakdown (2021-2023)](../figures/eda_delay_reasons_annual.png)

*Figure: Airline-wise annual delay-reason breakdown (2021-2023)*


![Monthly DGCA delay-reason share trajectory](../figures/eda_delay_reasons_monthly.png)

*Figure: Monthly DGCA delay-reason share trajectory*


![Pearson correlation heatmap](../figures/eda_corr_heatmap.png)

*Figure: Pearson correlation heatmap*


![Pairwise variable relationships](../figures/eda_pairplot.png)

*Figure: Pairwise variable relationships*


![OTP vs airport_traffic](../figures/eda_scatter_predictor.png)

*Figure: OTP vs airport_traffic*


![IQR outlier inspection (flagged, not deleted)](../figures/eda_outliers_otp.png)

*Figure: IQR outlier inspection (flagged, not deleted)*



---

## 11. Simple Linear Regression
- **Specification**: `OTP_PERCENTAGE = β0 + β1(airport_traffic) + ε`
- **Fitted Equation**: `otp_pct = 86.2405 + -0.000004 * airport_traffic`
- **Fit Statistics**: n = 2,590, R² = 0.0844, Adjusted R² = 0.0840, F = 238.51 (p = 1.54e-51), Pearson r = -0.2905
|  | model | coef | std_err | t | p_value | ci_low | ci_high | significant_5pct |
|---|---|---|---|---|---|---|---|---|
| Intercept | simple | 86.24 | 0.7142 | 120.8 | 0 | 84.84 | 87.64 | True |
| Q('airport_traffic') | simple | -4.094e-06 | 2.651e-07 | -15.44 | 1.54e-51 | -4.613e-06 | -3.574e-06 | True |

![Simple OLS regression fit](../figures/simple_regression_fit.png)

*Figure: Simple OLS regression fit*



---

## 12. Multiple Linear Regression
- **Formula**: `Q('otp_pct') ~ Q('airport_traffic') + Q('cancellation_rate_pct') + Q('precip_mm') + Q('wind_max_kmh') + Q('temp_mean_c') + Q('humidity_pct') + Q('sched_weekly_departures') + C(Q('airline')) + C(Q('season')) + C(Q('region'))`
- **Model Fit (Cluster-Robust by Airport)**: n = 2,157, R² = 0.4651, Adjusted R² = 0.4594, F = 4430872114573.91 (p = 1.13e-31)
|  | model | coef | std_err | t | p_value | ci_low | ci_high | significant_5pct |
|---|---|---|---|---|---|---|---|---|
| Intercept | cluster-by-airport | 103.1 | 15.08 | 6.838 | 8.016e-12 | 73.56 | 132.7 | True |
| C(Q('airline'))[T.Air India] | cluster-by-airport | 1.371 | 4.069 | 0.337 | 0.7361 | -6.604 | 9.346 | False |
| C(Q('airline'))[T.Air India Group] | cluster-by-airport | 7.921 | 4.538 | 1.745 | 0.08092 | -0.9738 | 16.82 | False |
| C(Q('airline'))[T.AirAsia India] | cluster-by-airport | 8.34 | 3.69 | 2.26 | 0.0238 | 1.108 | 15.57 | True |
| C(Q('airline'))[T.Akasa Air] | cluster-by-airport | 9.657 | 3.266 | 2.957 | 0.003106 | 3.256 | 16.06 | True |
| C(Q('airline'))[T.Alliance Air] | cluster-by-airport | -7.777 | 3.069 | -2.534 | 0.01127 | -13.79 | -1.762 | True |
| C(Q('airline'))[T.Go First] | cluster-by-airport | 0.1944 | 3.129 | 0.06212 | 0.9505 | -5.938 | 6.327 | False |
| C(Q('airline'))[T.IndiGo] | cluster-by-airport | 10.14 | 3.061 | 3.313 | 0.0009246 | 4.14 | 16.14 | True |
| C(Q('airline'))[T.Jet Airways] | cluster-by-airport | 5.976 | 6.863 | 0.8708 | 0.3839 | -7.475 | 19.43 | False |
| C(Q('airline'))[T.SpiceJet] | cluster-by-airport | -2.301 | 2.308 | -0.997 | 0.3188 | -6.825 | 2.223 | False |
| C(Q('airline'))[T.Vistara] | cluster-by-airport | 9.6 | 3.906 | 2.458 | 0.01397 | 1.945 | 17.26 | True |
| C(Q('season'))[T.post_monsoon] | cluster-by-airport | -3.219 | 1.211 | -2.657 | 0.007888 | -5.593 | -0.8442 | True |
| C(Q('season'))[T.summer_premonsoon] | cluster-by-airport | 2.473 | 2.112 | 1.171 | 0.2416 | -1.666 | 6.612 | False |
| C(Q('season'))[T.winter] | cluster-by-airport | -7.627 | 1.06 | -7.199 | 6.077e-13 | -9.704 | -5.551 | True |
| C(Q('region'))[T.North] | cluster-by-airport | 20.94 | 4.413 | 4.744 | 2.095e-06 | 12.29 | 29.59 | True |
| C(Q('region'))[T.South] | cluster-by-airport | 6.984 | 2.117 | 3.299 | 0.0009704 | 2.835 | 11.13 | True |
| C(Q('region'))[T.West] | cluster-by-airport | 6.831 | 2.871 | 2.379 | 0.01735 | 1.204 | 12.46 | True |
| Q('airport_traffic') | cluster-by-airport | -8.54e-06 | 1.769e-06 | -4.827 | 1.385e-06 | -1.201e-05 | -5.073e-06 | True |
| Q('cancellation_rate_pct') | cluster-by-airport | -1.035 | 0.1219 | -8.484 | 2.169e-17 | -1.274 | -0.7956 | True |
| Q('precip_mm') | cluster-by-airport | -0.006076 | 0.002532 | -2.399 | 0.01643 | -0.01104 | -0.001113 | True |
| Q('wind_max_kmh') | cluster-by-airport | 0.05319 | 0.1079 | 0.493 | 0.622 | -0.1583 | 0.2646 | False |
| Q('temp_mean_c') | cluster-by-airport | -0.5094 | 0.3461 | -1.472 | 0.1411 | -1.188 | 0.1689 | False |
| Q('humidity_pct') | cluster-by-airport | -0.02502 | 0.03545 | -0.7056 | 0.4804 | -0.0945 | 0.04447 | False |
| Q('sched_weekly_departures') | cluster-by-airport | -0.001078 | 0.001368 | -0.7881 | 0.4306 | -0.00376 | 0.001604 | False |


### Key Coefficient Interpretations (Associations Only)
- Q('cancellation_rate_pct'): a one-unit increase is associated with 1.035 lower otp_pct (holding other variables fixed); statistically significant (p=0.0000). Association only - not proof of causation.
- C(Q('season'))[T.winter]: a one-unit increase is associated with 7.627 lower otp_pct (holding other variables fixed); statistically significant (p=0.0000). Association only - not proof of causation.
- Q('airport_traffic'): a one-unit increase is associated with 0.000 lower otp_pct (holding other variables fixed); statistically significant (p=0.0000). Association only - not proof of causation.
- C(Q('region'))[T.North]: a one-unit increase is associated with 20.938 higher otp_pct (holding other variables fixed); statistically significant (p=0.0000). Association only - not proof of causation.
- C(Q('airline'))[T.IndiGo]: a one-unit increase is associated with 10.140 higher otp_pct (holding other variables fixed); statistically significant (p=0.0009). Association only - not proof of causation.
- C(Q('region'))[T.South]: a one-unit increase is associated with 6.984 higher otp_pct (holding other variables fixed); statistically significant (p=0.0010). Association only - not proof of causation.
- C(Q('airline'))[T.Akasa Air]: a one-unit increase is associated with 9.657 higher otp_pct (holding other variables fixed); statistically significant (p=0.0031). Association only - not proof of causation.
- C(Q('season'))[T.post_monsoon]: a one-unit increase is associated with 3.219 lower otp_pct (holding other variables fixed); statistically significant (p=0.0079). Association only - not proof of causation.

### Fixed-Effects Extension (Airport + Airline Fixed Effects)
|  | model | coef | std_err | t | p_value | ci_low | ci_high | significant_5pct |
|---|---|---|---|---|---|---|---|---|
| Intercept | airport fixed effects | 113.2 | 14.74 | 7.677 | 1.634e-14 | 84.29 | 142.1 | True |
| C(Q('airline'))[T.Air India] | airport fixed effects | 0.8812 | 4.263 | 0.2067 | 0.8362 | -7.474 | 9.237 | False |
| C(Q('airline'))[T.Air India Group] | airport fixed effects | 8.596 | 4.445 | 1.934 | 0.05313 | -0.116 | 17.31 | False |
| C(Q('airline'))[T.AirAsia India] | airport fixed effects | 7.52 | 4.054 | 1.855 | 0.06363 | -0.4264 | 15.47 | False |
| C(Q('airline'))[T.Akasa Air] | airport fixed effects | 9.826 | 3.308 | 2.97 | 0.002979 | 3.341 | 16.31 | True |
| C(Q('airline'))[T.Alliance Air] | airport fixed effects | -7.564 | 3.089 | -2.449 | 0.01433 | -13.62 | -1.51 | True |
| C(Q('airline'))[T.Go First] | airport fixed effects | -0.7473 | 3.6 | -0.2076 | 0.8355 | -7.803 | 6.308 | False |
| C(Q('airline'))[T.IndiGo] | airport fixed effects | 9.749 | 3.298 | 2.956 | 0.003118 | 3.285 | 16.21 | True |
| C(Q('airline'))[T.Jet Airways] | airport fixed effects | 5.936 | 7 | 0.848 | 0.3964 | -7.784 | 19.66 | False |
| C(Q('airline'))[T.SpiceJet] | airport fixed effects | -2.669 | 2.431 | -1.098 | 0.2724 | -7.434 | 2.097 | False |
| C(Q('airline'))[T.Vistara] | airport fixed effects | 9.017 | 4.16 | 2.168 | 0.03019 | 0.8636 | 17.17 | True |
| C(Q('season'))[T.post_monsoon] | airport fixed effects | -3.213 | 1.302 | -2.468 | 0.0136 | -5.764 | -0.661 | True |
| C(Q('season'))[T.summer_premonsoon] | airport fixed effects | 2.057 | 1.98 | 1.039 | 0.2988 | -1.823 | 5.937 | False |
| C(Q('season'))[T.winter] | airport fixed effects | -6.927 | 1.051 | -6.59 | 4.406e-11 | -8.988 | -4.867 | True |
| Q('airport_traffic') | airport fixed effects | -9.51e-06 | 2.172e-06 | -4.378 | 1.197e-05 | -1.377e-05 | -5.252e-06 | True |
| Q('cancellation_rate_pct') | airport fixed effects | -1.109 | 0.1135 | -9.768 | 1.544e-22 | -1.331 | -0.8862 | True |
| Q('precip_mm') | airport fixed effects | -0.005615 | 0.002281 | -2.462 | 0.01381 | -0.01009 | -0.001145 | True |
| Q('wind_max_kmh') | airport fixed effects | -0.006896 | 0.1253 | -0.05502 | 0.9561 | -0.2525 | 0.2388 | False |
| Q('temp_mean_c') | airport fixed effects | -0.3548 | 0.1911 | -1.857 | 0.06332 | -0.7293 | 0.01969 | False |
| Q('humidity_pct') | airport fixed effects | -0.02362 | 0.03885 | -0.6078 | 0.5433 | -0.09976 | 0.05253 | False |
| Q('sched_weekly_departures') | airport fixed effects | -0.0008245 | 0.001197 | -0.6886 | 0.4911 | -0.003171 | 0.001522 | False |


---

## 13. Regression Assumption Testing
| Assumption | Test | Result | Interpretation | Action Taken |
|---|---|---|---|---|
| Linearity | Ramsey RESET (powers of fitted values, order 2) | p = 6.368e-41 | Functional form misspecified (nonlinearity/omitted terms) | Compare against nonlinear ML models in Phase 2 |
| Normality of residuals | Jarque-Bera | JB=15810.86, p=0, skew=-2.11, kurtosis=15.57 | Residuals deviate from normal | Large n: point estimates stay consistent; used robust SEs for inference |
| Normality of residuals | Shapiro-Wilk | W=0.8833, p=1.52e-37 | Reject normality | Same as above |
| Homoscedasticity | Breusch-Pagan | LM=127.09, p=2.17e-16 | Heteroscedasticity detected | Reported HC3 and cluster-robust SEs |
| Homoscedasticity | White | LM=633.20, p=5.964e-69 | Heteroscedasticity detected | Robust SEs |
| Independence of errors | Durbin-Watson (rows ordered by entity, time) | DW=0.922 | Positive autocorrelation likely | Cluster-robust SEs by airport; lagged OTP used in Phase 2 |
| No multicollinearity | VIF / tolerance (numeric predictors) | max VIF = 1.96 | Acceptable (<5) | nan |
| Outliers / influence | Studentized residuals, leverage, Cook's D | /stud.resid/>3: 18; leverage>2k/n: 172; Cook's D>4/n: 81 | Flagged points may be genuine disruptions (storms, airline collapses) | No observations deleted; flagged rows exported for review |

![Residuals vs Fitted (Multiple OLS)](../figures/resid_vs_fitted_multiple.png)

*Figure: Residuals vs Fitted (Multiple OLS)*


![Component-plus-residual (CCPR) linearity plots](../figures/ccpr_multiple.png)

*Figure: Component-plus-residual (CCPR) linearity plots*


![Histogram of Multiple OLS residuals](../figures/resid_hist_multiple.png)

*Figure: Histogram of Multiple OLS residuals*


![Normal Q-Q plot of residuals](../figures/qq_multiple.png)

*Figure: Normal Q-Q plot of residuals*


![Residual autocorrelation function (ACF)](../figures/acf_multiple.png)

*Figure: Residual autocorrelation function (ACF)*


![Cook's distance influence diagnostics](../figures/cooks_multiple.png)

*Figure: Cook's distance influence diagnostics*



### Multicollinearity (VIF & Tolerance)
| variable | VIF | tolerance |
|---|---|---|
| airport_traffic | 1.243 | 0.8042 |
| cancellation_rate_pct | 1.039 | 0.9623 |
| precip_mm | 1.759 | 0.5685 |
| wind_max_kmh | 1.335 | 0.7489 |
| temp_mean_c | 1.472 | 0.6795 |
| humidity_pct | 1.958 | 0.5106 |
| sched_weekly_departures | 1.092 | 0.9154 |

![Predictor correlation matrix](../figures/corr_predictors_multiple.png)

*Figure: Predictor correlation matrix*



---

## 14. Estimator Validation
- **Chronological Cross-Validation (`TimeSeriesSplit`)**: Mean RMSE = 15.110 ± 5.151 percentage points across folds.
| fold | n_train | n_test | rmse | mae | r2 |
|---|---|---|---|---|---|
| 1 | 362 | 359 | 23.36 | 17.89 | -1.872 |
| 2 | 721 | 359 | 9.527 | 7.678 | 0.08628 |
| 3 | 1080 | 359 | 15.13 | 11.57 | 0.1094 |
| 4 | 1439 | 359 | 15.06 | 11.56 | 0.0596 |
| 5 | 1798 | 359 | 12.48 | 9.745 | 0.3259 |

|  | mean | std | ci_2.5% | ci_97.5% | cv_abs | share_valid | sign_stable |
|---|---|---|---|---|---|---|---|
| Intercept | 72.42 | 21.83 | 38.06 | 83.94 | 0.3015 | 1 | True |
| C(Q('airline'))[T.Air India] | 1.556 | 5.636 | -7.086 | 5.733 | 3.623 | 1 | False |
| C(Q('airline'))[T.Air India Group] | nan | nan | nan | nan | nan | 0 | False |
| C(Q('airline'))[T.AirAsia India] | 12.02 | 3.906 | 8.023 | 16.14 | 0.3249 | 1 | True |
| C(Q('airline'))[T.Akasa Air] | 14.01 | 5.475 | 10.34 | 17.69 | 0.3907 | 0.4 | True |
| C(Q('airline'))[T.Alliance Air] | -2.65 | 4.529 | -6.881 | 1.719 | 1.709 | 0.6 | False |
| C(Q('airline'))[T.Go First] | 7.208 | 4.921 | 0.4667 | 11.14 | 0.6827 | 1 | True |
| C(Q('airline'))[T.IndiGo] | 12.53 | 4.015 | 7.511 | 16.52 | 0.3205 | 1 | True |
| C(Q('airline'))[T.Jet Airways] | 7.615 | 1.551 | 5.762 | 9.562 | 0.2036 | 1 | True |
| C(Q('airline'))[T.SpiceJet] | 5.304 | 5.543 | -1.368 | 11.06 | 1.045 | 1 | False |
| C(Q('airline'))[T.Vistara] | 12.45 | 3.877 | 7.476 | 15.76 | 0.3115 | 1 | True |
| C(Q('season'))[T.post_monsoon] | -4.832 | 2.536 | -8.553 | -2.348 | 0.525 | 1 | True |
| C(Q('season'))[T.summer_premonsoon] | 2.976 | 3.536 | 0.42 | 8.402 | 1.188 | 1 | True |
| C(Q('season'))[T.winter] | -6.588 | 3.966 | -10.3 | -0.6671 | 0.602 | 1 | True |
| C(Q('region'))[T.North] | 31.35 | 6.511 | 21.41 | 36.78 | 0.2077 | 1 | True |
| C(Q('region'))[T.South] | 21.29 | 5.671 | 12.4 | 24.77 | 0.2663 | 1 | True |
| C(Q('region'))[T.West] | 19.78 | 9.929 | 4.193 | 25.6 | 0.5021 | 1 | True |
| Q('airport_traffic') | -6.302e-06 | 2.002e-06 | -8.424e-06 | -3.416e-06 | 0.3178 | 1 | True |
| Q('cancellation_rate_pct') | -0.7167 | 0.4658 | -1.306 | -0.1625 | 0.65 | 1 | True |
| Q('precip_mm') | -0.006452 | 0.003507 | -0.01185 | -0.003685 | 0.5436 | 1 | True |
| Q('wind_max_kmh') | 0.041 | 0.09223 | -0.03547 | 0.1785 | 2.25 | 1 | False |
| Q('temp_mean_c') | -0.2736 | 0.5006 | -0.6233 | 0.5056 | 1.83 | 1 | False |
| Q('humidity_pct') | 0.003667 | 0.07917 | -0.0512 | 0.1263 | 21.59 | 1 | False |
| Q('sched_weekly_departures') | -0.000751 | 0.003361 | -0.003213 | 0.004461 | 4.475 | 1 | False |


### Airport-Cluster Bootstrap (1,000 Replicates)
|  | mean | std | ci_2.5% | ci_97.5% | cv_abs | share_valid | sign_stable |
|---|---|---|---|---|---|---|---|
| Intercept | 105.7 | 22.01 | 73.83 | 157 | 0.2083 | 1 | True |
| C(Q('airline'))[T.Air India] | 0.8607 | 3.974 | -6.356 | 9.347 | 4.617 | 0.997 | False |
| C(Q('airline'))[T.Air India Group] | 8.005 | 4.336 | 1.281 | 16.87 | 0.5417 | 1 | True |
| C(Q('airline'))[T.AirAsia India] | 7.585 | 3.69 | 0.6001 | 15.56 | 0.4865 | 0.997 | True |
| C(Q('airline'))[T.Akasa Air] | 9.523 | 3.242 | 4.768 | 16.1 | 0.3405 | 1 | True |
| C(Q('airline'))[T.Alliance Air] | -7.887 | 3.098 | -13.44 | -1.67 | 0.3928 | 1 | True |
| C(Q('airline'))[T.Go First] | -0.6558 | 3.205 | -7.079 | 6.25 | 4.887 | 0.997 | False |
| C(Q('airline'))[T.IndiGo] | 9.773 | 3.253 | 3.755 | 16.41 | 0.3328 | 1 | True |
| C(Q('airline'))[T.Jet Airways] | 5.384 | 6.456 | -7.9 | 18.05 | 1.199 | 0.997 | False |
| C(Q('airline'))[T.SpiceJet] | -2.816 | 2.467 | -7.176 | 1.723 | 0.876 | 1 | False |
| C(Q('airline'))[T.Vistara] | 9.026 | 3.841 | 1.771 | 17.27 | 0.4256 | 0.997 | True |
| C(Q('season'))[T.post_monsoon] | -3.727 | 1.164 | -6.336 | -2.099 | 0.3125 | 1 | True |
| C(Q('season'))[T.summer_premonsoon] | 2.233 | 2.456 | -1.946 | 6.676 | 1.1 | 1 | False |
| C(Q('season'))[T.winter] | -8.488 | 1.482 | -11.51 | -6.094 | 0.1746 | 1 | True |
| C(Q('region'))[T.North] | 27.23 | 10.75 | 13.56 | 48.34 | 0.3948 | 0.669 | True |
| C(Q('region'))[T.South] | 17.11 | 17.88 | 1.73 | 54.15 | 1.045 | 0.975 | True |
| C(Q('region'))[T.West] | 18.6 | 15.59 | 4.708 | 58.04 | 0.8385 | 0.658 | True |
| Q('airport_traffic') | -9.278e-06 | 2.84e-06 | -1.325e-05 | -6.39e-06 | 0.3061 | 1 | True |
| Q('cancellation_rate_pct') | -1.07 | 0.1317 | -1.307 | -0.8939 | 0.1231 | 1 | True |
| Q('precip_mm') | -0.002899 | 0.006521 | -0.01043 | 0.01498 | 2.25 | 1 | False |
| Q('wind_max_kmh') | 0.02003 | 0.09776 | -0.1731 | 0.2359 | 4.88 | 1 | False |
| Q('temp_mean_c') | -0.8006 | 0.6163 | -2.106 | -0.1978 | 0.7698 | 1 | True |
| Q('humidity_pct') | -0.06807 | 0.06335 | -0.2228 | 0.02402 | 0.9306 | 1 | False |
| Q('sched_weekly_departures') | -0.000721 | 0.001698 | -0.002728 | 0.003105 | 2.355 | 1 | False |



---

## 15. Phase 1 Results
Phase 1 establishes that airline identity, seasonal dynamics, airport traffic volume, cancellation rate, and local weather exhibit statistically significant associations with monthly OTP, while Breusch-Pagan heteroscedasticity and panel autocorrelation require airport-clustered standard errors (HC3/cluster) rather than naive OLS standard errors. Nonlinear functional-form residuals (Ramsey RESET) motivate Phase 2 tree-ensemble models.

---

## 16. Feature Selection
Seven feature-selection criteria were evaluated strictly on the chronological training split (`1,869` rows): Pearson correlation, Variance Threshold, SelectKBest (F-test), Mutual Information, Recursive Feature Elimination (RFE), Random Forest importance, and OLS p-value significance.
- **Selected Numeric Features**: ['otp_lag1', 'otp_lag12', 'airport_traffic_lag1', 'wind_clim', 'sched_weekly_departures', 'peak_share', 'month_cos']
- **Selected Categorical Features**: ['airline', 'region']
|  | abs_correlation | variance_ok | f_regression | mutual_info | rfe_rank | rf_importance | ols_p_value |
|---|---|---|---|---|---|---|---|
| otp_lag1 | 0.8068 | True | 3481 | 0.6698 | 1 | 0.792 | 2.716e-167 |
| otp_lag12 | 0.2839 | True | 163.7 | 0.09351 | 17 | 0.02062 | 0.1035 |
| airport_traffic_lag1 | 0.4318 | True | 427.8 | 0.3364 | 1 | 0.03159 | 4.935e-39 |
| cancellation_rate_lag1 | 0.04204 | True | 3.306 | 0.1315 | 18 | 0.02107 | 0.2275 |
| precip_clim | 0.0002414 | True | 0.0001088 | 0.05902 | 13 | 0.01161 | 0.1758 |
| wind_clim | 0.1393 | True | 36.92 | 0.07671 | 6 | 0.01059 | 0.0002469 |
| temp_clim | 0.1249 | True | 29.6 | 0.08912 | 19 | 0.009222 | 0.4296 |
| humidity_clim | 0.0789 | True | 11.69 | 0.08535 | 16 | 0.01288 | 0.4383 |
| sched_weekly_departures | 0.1752 | True | 59.11 | 0.2223 | 5 | 0.01729 | 0.0004292 |
| peak_share | 0.06408 | True | 7.699 | 0.1911 | 11 | 0.01531 | 0.007343 |
| weekend_days | 0.0222 | True | 0.921 | 0.01096 | 14 | 0.006646 | 0.0385 |
| month_sin | 0.02498 | True | 1.166 | 0 | 3 | 0.02542 | 0.0003859 |
| month_cos | 0.1863 | True | 67.14 | 0.01963 | 9 | 0.008286 | 0.04592 |
| airline_Air India | 0.08425 | True | 13.35 | 0.006287 | 20 | 0.001343 | nan |
| airline_Air India Group | 0.004506 | True | 0.0379 | 0 | 1 | 1.473e-05 | nan |
| airline_AirAsia India | 0.1692 | True | 55.02 | 0.01307 | 1 | 0.0002588 | 0.03833 |
| airline_Akasa Air | 0.01854 | True | 0.6419 | 0 | 1 | 0.0002446 | 0.03029 |
| airline_Alliance Air | 0.3167 | True | 208.1 | 0.05111 | 1 | 0.003962 | 2.071e-05 |
| airline_Go First | 0.03078 | True | 1.77 | 0.0008882 | 4 | 0.001604 | 0.1945 |
| airline_IndiGo | 0.1682 | True | 54.33 | 0.02457 | 1 | 0.0003986 | 0.0008205 |
| airline_Jet Airways | 0.0112 | True | 0.2341 | 0.002922 | 2 | 0.0004994 | nan |
| airline_SpiceJet | 0.1401 | True | 37.38 | 0.01607 | 15 | 0.001948 | 0.03667 |
| airline_Vistara | 0.1549 | True | 45.9 | 0.01846 | 1 | 0.0004037 | 0.004256 |
| season_post_monsoon | 0.0571 | True | 6.107 | 0.008185 | 1 | 0.002721 | 0.1231 |
| season_summer_premonsoon | 0.1375 | True | 35.98 | 0.01035 | 7 | 0.0002704 | 0.4436 |
| season_winter | 0.1721 | True | 56.97 | 0.01202 | 8 | 0.0005709 | 0.1894 |
| region_North | 0.003652 | True | 0.02491 | 0.004484 | 1 | 0.0002683 | nan |
| region_South | 0.1829 | True | 64.58 | 0.03997 | 10 | 0.0008019 | 3.232e-19 |
| region_West | 0.2037 | True | 80.8 | 0.05177 | 12 | 0.00219 | 2.426e-13 |

|  | correlation | variance_threshold | select_k_best_F | mutual_information | rfe | random_forest | ols_significance | votes |
|---|---|---|---|---|---|---|---|---|
| otp_lag1 | True | True | True | True | True | True | True | 7 |
| airport_traffic_lag1 | True | True | True | True | True | True | True | 7 |
| sched_weekly_departures | True | True | True | True | False | True | True | 6 |
| otp_lag12 | True | True | True | True | False | True | False | 5 |
| airline_AirAsia India | True | True | True | False | True | False | True | 5 |
| airline_Alliance Air | True | True | True | False | True | False | True | 5 |
| peak_share | False | True | False | True | False | True | True | 4 |
| month_cos | True | True | True | False | False | False | True | 4 |
| wind_clim | False | True | False | True | False | True | True | 4 |
| region_South | True | True | True | False | False | False | True | 4 |
| region_West | True | True | True | False | False | False | True | 4 |
| precip_clim | False | True | False | True | False | True | False | 3 |
| cancellation_rate_lag1 | False | True | False | True | False | True | False | 3 |
| season_winter | True | True | True | False | False | False | False | 3 |
| airline_Vistara | False | True | False | False | True | False | True | 3 |
| humidity_clim | False | True | False | True | False | True | False | 3 |
| month_sin | False | True | False | False | False | True | True | 3 |
| airline_IndiGo | False | True | False | False | True | False | True | 3 |
| airline_Akasa Air | False | True | False | False | True | False | True | 3 |
| weekend_days | False | True | False | False | False | False | True | 2 |
| temp_clim | False | True | False | True | False | False | False | 2 |
| airline_SpiceJet | False | True | False | False | False | False | True | 2 |
| season_post_monsoon | False | True | False | False | True | False | False | 2 |
| region_North | False | True | False | False | True | False | False | 2 |
| airline_Air India Group | False | True | False | False | True | False | False | 2 |
| airline_Jet Airways | False | True | False | False | False | False | False | 1 |
| airline_Go First | False | True | False | False | False | False | False | 1 |
| airline_Air India | False | True | False | False | False | False | False | 1 |
| season_summer_premonsoon | False | True | False | False | False | False | False | 1 |


---

## 17. Ridge Regression
L2-penalized linear regression shrinks correlated predictors smoothly without zeroing coefficients (`alpha` tuned via `TimeSeriesSplit` CV: **41.25**).
![Ridge CV RMSE vs regularization alpha](../figures/ridge_alpha_vs_rmse.png)

*Figure: Ridge CV RMSE vs regularization alpha*



---

## 18. LASSO Regression
L1-penalized regression performs simultaneous shrinkage and sparse variable selection (`alpha` tuned via `TimeSeriesSplit` CV: **0.3888**).
![Ridge and LASSO coefficient paths](../figures/ridge_lasso_paths.png)

*Figure: Ridge and LASSO coefficient paths*


|  | OLS | Ridge | LASSO | LASSO_eliminated |
|---|---|---|---|---|
| otp_lag1 | 10.16 | 10.19 | 11.46 | False |
| otp_lag12 | 0.4758 | 0.6101 | 0.7132 | False |
| airport_traffic_lag1 | -4.477 | -4.06 | -2.108 | False |
| wind_clim | 0.3062 | 0.1888 | 0 | True |
| sched_weekly_departures | 0.9996 | 0.8555 | 0.0814 | False |
| peak_share | -0.6293 | -0.5644 | -0 | True |
| month_cos | -0.4119 | -0.4771 | -0.2192 | False |
| airline_Air India | -0.4394 | -1.139 | -0 | True |
| airline_Air India Group | 5.023 | 0.855 | 0 | True |
| airline_AirAsia India | 2.508 | 1.326 | 0 | True |
| airline_Akasa Air | 3.744 | 1.891 | 0 | True |
| airline_Alliance Air | -3.596 | -3.591 | -0 | True |
| airline_Go First | 0.9062 | 0.05216 | 0 | True |
| airline_IndiGo | 3.322 | 2.053 | 0 | True |
| airline_Jet Airways | -0.7054 | -0.3875 | -0 | True |
| airline_SpiceJet | -0.8157 | -1.483 | -0 | True |
| airline_Vistara | 2.73 | 1.54 | 0 | True |
| region_North | 6.086 | 4.086 | 1.051 | False |
| region_South | -0.7069 | -1.513 | -0 | True |
| region_West | -1.78 | -2.539 | -0 | True |


---

## 19. Machine Learning Models
Chronologically tuned scikit-learn pipelines (imputation/encoding inside CV folds to eliminate leakage) were trained for **Random Forest**, **Gradient Boosting**, and **HistGradientBoosting** using `TimeSeriesSplit`:
- **Random Forest best params**: `{'model__max_depth': None, 'model__max_features': 0.6, 'model__min_samples_leaf': 3, 'model__n_estimators': 200}`
- **Gradient Boosting best params**: `{'model__learning_rate': 0.1, 'model__max_depth': 2, 'model__n_estimators': 200, 'model__subsample': 0.8}`
- **HistGradientBoosting best params**: `{'model__learning_rate': 0.03, 'model__max_depth': 3, 'model__max_iter': 200}`

---

## 20. Model Evaluation
All models were evaluated on the identical held-out chronological test window (2025-04-01 onward, n = 665) with predictions bounded to [0, 100]%:
![Evaluation diagnostics: Multiple Linear Regression](../figures/eval_multiple_linear_regression.png)

*Figure: Evaluation diagnostics: Multiple Linear Regression*


![Evaluation diagnostics: Random Forest](../figures/eval_random_forest.png)

*Figure: Evaluation diagnostics: Random Forest*


![Evaluation diagnostics: Gradient Boosting](../figures/eval_gradient_boosting.png)

*Figure: Evaluation diagnostics: Gradient Boosting*



---

## 21. Comparative Analysis
|  | R2 | Adj_R2 | MAE | MSE | RMSE | CV_RMSE_mean | CV_RMSE_std | complexity_rank | gen_gap_RMSE |
|---|---|---|---|---|---|---|---|---|---|
| Multiple Linear Regression | 0.6236 | 0.6119 | 8.876 | 158.9 | 12.61 | 10.22 | 1.406 | 2 | 2.391 |
| Ridge | 0.6298 | 0.6183 | 8.742 | 156.3 | 12.5 | 10.58 | 2.721 | 3 | 1.917 |
| LASSO | 0.6529 | 0.6421 | 8.382 | 146.5 | 12.1 | 9.938 | 1.302 | 3 | 2.167 |
| Random Forest | 0.5368 | nan | 9.226 | 195.5 | 13.98 | 9.911 | 1.205 | 5 | 4.072 |
| Gradient Boosting | 0.5052 | nan | 9.164 | 208.9 | 14.45 | 9.476 | 0.5838 | 5 | 4.976 |
| HistGradientBoosting | 0.5777 | nan | 8.877 | 178.3 | 13.35 | 9.974 | 1.548 | 5 | 3.377 |
| Simple Linear Regression | 0.6721 | 0.6716 | 8.231 | 138.4 | 11.77 | 9.702 | 1.247 | 1 | 2.064 |
| Naive (last month's OTP) | 0.673 | nan | 8.105 | 138.1 | 11.75 | nan | nan | 0 | nan |

![Held-out test RMSE comparison across statistical, regularized, and ML models](../figures/model_comparison_rmse.png)

*Figure: Held-out test RMSE comparison across statistical, regularized, and ML models*



---

## 22. Final Model Selection
- **Lowest Test RMSE Model**: Simple Linear Regression
- **Selected Final Model**: **Simple Linear Regression**
- **Decision Rule**: simplest model with test RMSE within 5% of the best model
- **Beats Naive Last-Month Persistence Baseline**: False
- **Permutation Feature Importance (Held-Out Test Set)**:
|  | importance | std |
|---|---|---|
| otp_lag1 | 14 | 0.4891 |


---

## 23. Real-World Interpretation
- **Airport Punctuality**: Among observed airports (>=6 months), lowest mean OTP is **GAU** (67.3%) and highest is **HYD** (80.6%).
- **Seasonal Disruption (Monsoon vs Other)**: Monsoon mean OTP = 78.81% vs non-monsoon 75.25% (Welch t = 4.84, p = 1.43e-06).
- **The Butterfly Effect (Reactionary Delays)**: Across 2019-01-01 to 2026-09-01 DGCA monthly reports, reactionary delays averaged **64.7%** of all domestic delays, showing how upstream schedule perturbations propagate across aircraft rotations.
- **Airline-Level Delay Structure (2021-2023)**: Reactionary share peaked at **79.5%** for AirAsia India (annual Rajya Sabha / DGCA Annexure-II).
- **Predictive Generalization**: On the chronological hold-out (2025-04-01 onward), **Simple Linear Regression** was selected by the parsimony-accuracy rule (`simplest model with test RMSE within 5% of the best model`) and does not beat the naive persistence baseline.
- **Causal Caution**: All regression slopes represent statistical associations at the airport-airline-month aggregation level, not proven flight-to-flight causal propagation.

---

## 24. Limitations
# Limitations (to state in the viva)
1. OTP is aggregated (airport/airline-month), not flight-level arrival delay. `ARR_DELAY_MINUTES` is not modelled.
2. The Hugging Face dataset contains schedules only; it supplies activity features, never delays.
3. Delay-reason data is annual and airline-level; it is analysed separately and not repeated onto monthly rows.
4. Not every state/airport has OTP observations; coverage tables and maps show exactly what exists.
5. Open-Meteo is gridded reanalysis at airport coordinates, not runway observations. Predictive models use prior-year same-month climatology, not the actual weather of the month being predicted.
6. Observational regression: coefficients are associations. Contemporaneous variables (traffic, cancellations, weather) are used for *explanation* in Phase 1 only.
7. DGCA-reported OTP definitions/thresholds (e.g. 15 minutes) can change over time; check the footnotes of each report.
8. Airport composition in the sample can change across months, so national monthly means partly reflect which airports are reported.

---

## 25. Conclusion
This study delivers a complete, reproducible statistical and machine learning investigation of Indian domestic aviation punctuality across 10 airports and 11 airlines (2019-01-01 to 2026-09-01). Combining formal econometric diagnostics (heteroscedasticity- and cluster-robust inference, Ramsey RESET, VIF, TimeSeriesSplit CV, and cluster bootstrap) with strictly leak-free chronological ML pipelines demonstrates both the dominance of reactionary delay propagation in Indian aviation and the predictive value of lagged operational momentum and climatological priors.

---

## 26. Future Scope
1. Incorporate flight-level ADS-B / tail-number rotation logs to move from network-level reactionary shares to causal aircraft rotation delay graphs.
2. Extend coverage beyond DGCA's 10 reported metro/major airports as DGCA expands monthly OTP disclosures to Tier-2/Tier-3 UDAN airports.
3. Integrate hourly METAR visibility / fog warnings (especially winter RVR at DEL/LKO) alongside monthly reanalysis summaries.

---

## 27. References
1. Directorate General of Civil Aviation (DGCA), *Monthly Domestic Air Traffic Reports (2019–2026)*, https://www.dgca.gov.in/
2. Ministry of Civil Aviation / Rajya Sabha Unstarred Question No. 192 (05 Feb 2024), *Annexure I & II: Airline-wise Cancellations and Delay Reasons*, https://sansad.in/getFile/annex/263/AU192.pdf?source=pqars
3. DGCA Airport Monthly Traffic (`mkubicek/india-aviation-stats`) & AAI Traffic Data (`wireman27/aai-traffic-data`)
4. Indian Domestic Airline Schedules (`Gokul99400/IndianDomesticAirlineDataset`), https://huggingface.co/datasets/Gokul99400/IndianDomesticAirlineDataset
5. Open-Meteo Historical Weather API (https://open-meteo.com/) & NASA POWER MERRA-2 Reanalysis (https://power.larc.nasa.gov/)
6. OurAirports Public Domain Airport Reference (https://davidmegginson.github.io/ourairports-data/airports.csv)
7. Seabold & Perktold (2010), *statsmodels*; Pedregosa et al. (2011), *scikit-learn*.
