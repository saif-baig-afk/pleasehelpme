"""Orchestrates loading -> audit -> tables A-D -> processed files."""
from __future__ import annotations

import pandas as pd

from ..feature_engineering.build import build_primary_table, load_delay_reasons, route_network
from ..utils.config import INTERIM, PROCESSED, RAW, get_logger, load_config
from ..utils.io import save_frame, save_json, save_table
from .airports import build_airport_reference, coverage_table, state_coverage, state_reference
from .audit import audit_frame, decide
from .clean import CleaningLog, load_performance, load_schedules, load_traffic, monthly_weather, schedule_monthly

log = get_logger(__name__)


def run_audit_and_build() -> pd.DataFrame:
    cfg = load_config()
    clog = CleaningLog()
    records = []

    airports = build_airport_reference(RAW / "ourairports" / "airports.csv")
    save_frame(airports, PROCESSED / "airport_reference")
    records.append(audit_frame(airports, "airport_reference", source="OurAirports (davidmegginson.github.io/ourairports-data)",
                               license_="Public domain", observation_level="airport", airport_col="airport_iata", state_col="state",
                               file_path=RAW / "ourairports" / "airports.csv",
                               decision="Accepted with limitations", decision_reason="Authoritative coordinates/codes; state derived from ISO region; not an official AAI list."))

    perf = load_performance(clog)
    p_dec, p_why = decide(float(perf["otp_pct"].isna().mean() * 100), len(perf), True, True)
    records.append(audit_frame(perf, "performance_dgca", source="DGCA monthly reports (user-extracted, see source_file column)",
                               license_="Government of India open data (verify per file)", observation_level="airport x airline x month",
                               date_col="date", airline_col="airline", airport_col="airport_iata",
                               leakage_note="otp_pct and cancellation_rate_pct are contemporaneous with the target; only lagged values used for prediction.",
                               decision=p_dec, decision_reason=p_why))

    traffic = load_traffic(clog)
    traffic_states: list[str] = []
    if traffic is not None:
        records.append(audit_frame(traffic, "airport_traffic", source="DGCA monthly citypair + AAI traffic reports (mkubicek/wireman27)",
                                   license_="MIT / Open Data", observation_level="airport x month",
                                   date_col="date", airport_col="airport_iata",
                                   decision="Accepted with limitations", decision_reason="Predictor only; airport traffic covers 154 airports, OTP covers 10 metro/major airports."))
        traffic_states = list(airports.loc[airports["airport_iata"].isin(set(traffic["airport_iata"])), "state"].dropna().unique())
    weather = monthly_weather()
    if weather is not None:
        records.append(audit_frame(weather, "weather_monthly", source="Open-Meteo Archive API + NASA POWER MERRA-2 reanalysis",
                                   license_="CC BY 4.0 / Public Domain (NASA)", observation_level="airport x month",
                                   date_col="date", airport_col="airport_iata",
                                   decision="Accepted with limitations", decision_reason="Gridded reanalysis at airport coordinates, not runway METAR; daily->monthly aggregation."))
    sched = load_schedules(clog, airports=airports)
    sched_m = None
    if sched is not None:
        records.append(audit_frame(sched, "schedules_hf", source="huggingface.co/datasets/Gokul99400/IndianDomesticAirlineDataset",
                                   license_="Check dataset card", observation_level="scheduled flight (route x airline)",
                                   airline_col="airline", airport_col="origin",
                                   decision="Accepted with limitations", decision_reason="Schedules only - never used as actual performance."))
        months = pd.date_range(perf["date"].min(), perf["date"].max(), freq="MS")
        sched_m = schedule_monthly(sched, months, cfg["peak_hours"])
        rn = route_network(sched)
        save_frame(rn, PROCESSED / "route_network")
        records.append(audit_frame(rn, "route_network", source="Derived from HF IndianDomesticAirlineDataset schedules",
                                   license_="Check dataset card", observation_level="origin x destination x airline",
                                   airline_col="airline", airport_col="origin",
                                   decision="Accepted with limitations", decision_reason="Schedule-derived network frequency only."))
    delay = load_delay_reasons()
    if delay is not None:
        save_frame(delay, PROCESSED / "airline_year_delay_reasons")
        records.append(audit_frame(delay, "airline_year_delay_reasons", source="Rajya Sabha Unstarred Q192 (DGCA/MoCA Annexure-II, 2021-2023)",
                                   license_="Government of India open parliamentary record", observation_level="airline x year",
                                   airline_col="airline",
                                   decision="Accepted with limitations", decision_reason="Annual airline-level counts; analysed separately and never repeated onto monthly rows."))
    monthly_rsn_files = sorted((RAW / "manual").glob("monthly_delay_reasons*.csv"))
    if monthly_rsn_files:
        mrsn = pd.concat([pd.read_csv(f) for f in monthly_rsn_files], ignore_index=True)
        mrsn["date"] = pd.to_datetime(dict(year=mrsn["year"].astype(int), month=mrsn["month"].astype(int), day=1))
        save_frame(mrsn, PROCESSED / "monthly_delay_reasons")
        records.append(audit_frame(mrsn, "monthly_delay_reasons", source="DGCA Monthly Domestic Air Traffic Reports (2019-2026)",
                                   license_="Government of India open data", observation_level="national x month",
                                   date_col="date",
                                   decision="Accepted with limitations", decision_reason="National monthly delay-reason shares (%); analysed separately from airport-airline OTP."))

    # Table B: airport x month weather + traffic + schedule activity
    table_b_parts = [p for p in (traffic, weather, sched_m) if p is not None and not p.empty]
    if table_b_parts:
        tb = table_b_parts[0].copy()
        for part in table_b_parts[1:]:
            tb = tb.merge(part, on=["date", "airport_iata"], how="outer")
        tb = tb.merge(airports[["airport_iata", "airport_name", "city", "state", "region"]], on="airport_iata", how="left")
        save_frame(tb.sort_values(["airport_iata", "date"]).reset_index(drop=True), PROCESSED / "airport_month_weather_traffic")

    primary = build_primary_table(perf, airports, traffic, weather, sched_m, cfg)
    save_frame(primary, PROCESSED / "airport_airline_month")

    cov = coverage_table(airports, perf["airport_iata"].unique(),
                         sched["origin"].dropna().unique() if sched is not None else [],
                         weather["airport_iata"].unique() if weather is not None else [],
                         traffic_states=traffic_states)
    save_frame(cov, PROCESSED / "airport_coverage")
    save_table(state_coverage(state_reference(), cov), "state_coverage", index=False)

    audit_df = pd.DataFrame(records)
    save_table(audit_df, "data_quality_decisions", index=False)
    save_table(clog.to_frame(), "cleaning_log", index=False)
    log.info("primary table: %d rows, %d airports, %d airlines", len(primary), primary.airport_iata.nunique(), primary.airline.nunique())
    return audit_df
