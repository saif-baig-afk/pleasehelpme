"""Streamlit dashboard. Run: streamlit run dashboard/app.py
Shows only observed data and saved model outputs; predictions are labelled as model estimates, never as observations."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Butterfly Effect - Indian Aviation", layout="wide")
P, T, M = ROOT / "data" / "processed", ROOT / "reports" / "tables", ROOT / "artifacts" / "metrics"


@st.cache_data
def load(name):
    f = P / f"{name}.parquet"
    return pd.read_parquet(f) if f.exists() else (pd.read_csv(P / f"{name}.csv", parse_dates=["date"]) if (P / f"{name}.csv").exists() else None)


df = load("airport_airline_month")
if df is None:
    st.error("Processed data not found. Run scripts/preprocess_data.py first."); st.stop()
df["date"] = pd.to_datetime(df["date"])

st.sidebar.header("Filters")
regions = st.sidebar.multiselect("Region", sorted(df.region.dropna().unique()))
states = st.sidebar.multiselect("State", sorted(df.state.dropna().unique()))
airports = st.sidebar.multiselect("Airport", sorted(df.airport_iata.unique()))
airlines = st.sidebar.multiselect("Airline", sorted(df.airline.unique()))
years = st.sidebar.multiselect("Year", sorted(df.year.unique()))
months = st.sidebar.multiselect("Month", list(range(1, 13)))
f = df
for col, sel in [("region", regions), ("state", states), ("airport_iata", airports), ("airline", airlines), ("year", years), ("month", months)]:
    if sel:
        f = f[f[col].isin(sel)]

st.title("The Butterfly Effect of Flight Delays - India")
st.caption("Source: DGCA-derived monthly OTP (user-extracted), OurAirports, Open-Meteo, schedule dataset. Coverage is partial; absent airports/states have no observations. "
           "Aggregated OTP is not flight-level delay.")
tabs = st.tabs(["Overview", "Airports", "Airlines", "Coverage", "Trends", "Delay reasons", "Weather", "Regression", "Assumptions", "Models", "Predict"])

with tabs[0]:
    c = st.columns(4); c[0].metric("Rows", f"{len(f):,}"); c[1].metric("Airports", f.airport_iata.nunique())
    c[2].metric("Airlines", f.airline.nunique()); c[3].metric("Mean OTP (%)", f"{f.otp_pct.mean():.1f}")
with tabs[1]:
    a = f.groupby("airport_iata").otp_pct.agg(["mean", "count"]).sort_values("mean").reset_index()
    st.plotly_chart(px.bar(a.head(30), x="mean", y="airport_iata", orientation="h", labels={"mean": "Mean OTP (%)", "airport_iata": "Airport"}, title="Lowest-OTP airports in selection"), use_container_width=True)
with tabs[2]:
    a = f.groupby("airline").otp_pct.mean().sort_values().reset_index()
    st.plotly_chart(px.bar(a, x="otp_pct", y="airline", orientation="h", labels={"otp_pct": "Mean OTP (%)"}, title="Airline mean OTP"), use_container_width=True)
with tabs[3]:
    cov = load("airport_coverage")
    if cov is not None:
        cov = cov.dropna(subset=["latitude", "longitude"]).copy()
        cov["coverage"] = cov.apply(lambda r: "Performance observed" if r.has_performance_obs else ("Schedules only" if r.has_schedule_obs else ("Weather only" if r.has_weather_obs else "No usable records")), axis=1)
        fig = px.scatter_geo(cov, lat="latitude", lon="longitude", color="coverage", hover_name="airport_name", hover_data=["airport_iata", "state"])
        fig.update_geos(lonaxis_range=[67, 98], lataxis_range=[6, 38]); st.plotly_chart(fig, use_container_width=True)
    sc = T / "state_coverage.csv"
    if sc.exists(): st.dataframe(pd.read_csv(sc))
with tabs[4]:
    t = f.groupby("date").otp_pct.mean().reset_index()
    st.plotly_chart(px.line(t, x="date", y="otp_pct", labels={"otp_pct": "Mean OTP (%)", "date": "Month"}, title="Monthly mean OTP"), use_container_width=True)
with tabs[5]:
    d = load("airline_year_delay_reasons")
    dm = load("monthly_delay_reasons")
    if d is not None:
        st.subheader("Annual Airline-Wise Delay Reasons (2021-2023 DGCA/Rajya Sabha)")
        st.dataframe(d)
    else:
        st.info("No annual delay-reason file supplied.")
    if dm is not None:
        st.subheader("Monthly National Delay Reasons Share (2019-2026 DGCA)")
        dm["date"] = pd.to_datetime(dm["date"])
        rcols = [c for c in ["reactionary_pct", "atc_pct", "ops_pct", "weather_pct", "tech_pct"] if c in dm]
        st.plotly_chart(px.line(dm.sort_values("date"), x="date", y=rcols, title="Monthly Delay-Reason Shares (%)"), use_container_width=True)
with tabs[6]:
    wcols = [c for c in ["precip_mm", "wind_max_kmh", "temp_mean_c", "humidity_pct"] if c in f and f[c].notna().any()]
    if wcols:
        w = st.selectbox("Weather variable", wcols)
        st.plotly_chart(px.scatter(f.sample(min(len(f), 4000), random_state=0), x=w, y="otp_pct", opacity=.4, trendline="ols"), use_container_width=True)
    else:
        st.info("No weather data available for this selection.")
def show(name):
    p = T / f"{name}.csv"
    st.dataframe(pd.read_csv(p)) if p.exists() else st.info(f"{name} not generated yet.")
with tabs[7]:
    show("multiple_regression_cluster")
with tabs[8]:
    show("assumptions_multiple")
with tabs[9]:
    show("model_comparison")
with tabs[10]:
    st.warning("Values below are MODEL ESTIMATES, not observed operational data.")
    mp = ROOT / "artifacts" / "models" / "final_model.joblib"
    pr = ROOT / "artifacts" / "predictions" / "test_predictions.csv"
    p2_path = M / "phase2_results.json"
    if mp.exists() and p2_path.exists():
        import joblib, numpy as np
        model = joblib.load(mp)
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        st.subheader(f"Interactive OTP Estimator ({p2['final_model']})")
        c1, c2, c3 = st.columns(3)
        sel_ap = c1.selectbox("Airport", sorted(df.airport_iata.unique()))
        sel_al = c2.selectbox("Airline", sorted(df.airline.unique()))
        sel_mo = c3.slider("Month", 1, 12, 7)
        sub_ap = df[(df.airport_iata == sel_ap) & (df.airline == sel_al)]
        default_lag1 = float(sub_ap["otp_lag1"].dropna().iloc[-1]) if not sub_ap["otp_lag1"].dropna().empty else 75.0
        default_traf = float(sub_ap["airport_traffic_lag1"].dropna().iloc[-1]) if "airport_traffic_lag1" in sub_ap and not sub_ap["airport_traffic_lag1"].dropna().empty else float(df["airport_traffic_lag1"].median())
        c4, c5, c6 = st.columns(3)
        lag1 = c4.slider("Prior Month OTP (%)", 0.0, 100.0, round(default_lag1, 1))
        lag12 = c5.slider("Same Month Last Year OTP (%)", 0.0, 100.0, round(default_lag1, 1))
        traf_lag = c6.number_input("Prior Month Airport Passengers", value=float(default_traf), min_value=0.0, step=50000.0)
        ap_row = df[df.airport_iata == sel_ap].iloc[-1]
        season = "winter" if sel_mo in (12, 1, 2) else ("summer_premonsoon" if sel_mo in (3, 4, 5) else ("monsoon" if sel_mo in (6, 7, 8, 9) else "post_monsoon"))
        def _med(col, fallback):
            s = df[(df.airport_iata == sel_ap) & (df.month == sel_mo)][col].dropna() if col in df else pd.Series(dtype=float)
            if s.empty and col in df:
                s = df[col].dropna()
            return float(s.median()) if not s.empty else fallback
        row = {
            "otp_lag1": lag1, "otp_lag12": lag12, "airport_traffic_lag1": traf_lag,
            "cancellation_rate_lag1": float(sub_ap["cancellation_rate_lag1"].dropna().median()) if "cancellation_rate_lag1" in sub_ap and sub_ap["cancellation_rate_lag1"].notna().any() else 1.5,
            "precip_clim": _med("precip_clim", 50.0),
            "wind_clim": _med("wind_clim", 18.0),
            "temp_clim": _med("temp_clim", 27.0),
            "humidity_clim": _med("humidity_clim", 65.0),
            "sched_weekly_departures": float(ap_row.get("sched_weekly_departures", df["sched_weekly_departures"].median()) if "sched_weekly_departures" in df else 0.0),
            "peak_share": float(ap_row.get("peak_share", 0.4) if "peak_share" in df else 0.4),
            "weekend_days": 8,
            "month_sin": float(np.sin(2 * np.pi * sel_mo / 12)),
            "month_cos": float(np.cos(2 * np.pi * sel_mo / 12)),
            "airline": sel_al, "season": season, "region": ap_row["region"],
        }
        cols = [p2["simple_predictor"]] if p2["final_model"] == "Simple Linear Regression" else (p2["selected_numeric"] + p2["selected_categorical"])
        pred_val = float(np.clip(model.predict(pd.DataFrame([row])[cols])[0], 0, 100))
        st.metric("Estimated OTP (%) — Model Estimate", f"{pred_val:.2f}%")
    if pr.exists():
        p = pd.read_csv(pr, parse_dates=["date"]); st.write("Held-out predictions (columns other than otp_pct are model outputs):"); st.dataframe(p.head(200))
    else:
        st.info("Run scripts/run_phase2.py first.")
