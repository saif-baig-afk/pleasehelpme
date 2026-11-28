"""Build the analytical tables. Observation levels are kept separate (brief section 5):

A. airport_airline_month  (primary; target = otp_pct)
B. airport_month_weather_traffic
C. route_network          (schedules; NOT performance)
D. airline_year_delay_reasons (annual; never repeated onto monthly rows)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.config import RAW, get_logger
from ..preprocessing.clean import CleaningLog, standardise_airline, standardise_columns

log = get_logger(__name__)


def season_of(month: int, seasons: dict) -> str:
    for name, months in seasons.items():
        if month in months:
            return name
    return "unknown"


def add_calendar_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["season"] = df["month"].map(lambda m: season_of(m, cfg["seasons"]))
    df["monsoon_flag"] = (df["season"] == "monsoon").astype(int)
    df["winter_flag"] = (df["season"] == "winter").astype(int)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    # weekend days in the month (Sat/Sun count) - the finest weekend info available at monthly resolution
    df["weekend_days"] = df["date"].map(lambda d: int(sum(day.weekday() >= 5 for day in pd.date_range(d, d + pd.offsets.MonthEnd(0)))))
    return df


def add_lags(df: pd.DataFrame, entity_cols: list[str], col: str, new: str, months_back: int) -> pd.DataFrame:
    """Value of `col` exactly `months_back` calendar months earlier for the same entity (gap-safe merge, not .shift)."""
    lag = df[entity_cols + ["date", col]].copy()
    lag["date"] = lag["date"] + pd.DateOffset(months=months_back)
    lag = lag.rename(columns={col: new}).drop_duplicates(entity_cols + ["date"])
    return df.merge(lag, on=entity_cols + ["date"], how="left")


def add_climatology(df: pd.DataFrame, weather_col: str, new: str) -> pd.DataFrame:
    """Mean of the same calendar month in STRICTLY EARLIER years at the same airport (no future leakage)."""
    w = df[["airport_iata", "date", "year", "month", weather_col]].drop_duplicates(["airport_iata", "date"]).sort_values(["airport_iata", "month", "year"])
    w[new] = w.groupby(["airport_iata", "month"])[weather_col].transform(lambda s: s.shift(1).expanding().mean())
    return df.merge(w[["airport_iata", "date", new]], on=["airport_iata", "date"], how="left")


def build_primary_table(perf: pd.DataFrame, airports: pd.DataFrame, traffic, weather, sched_m, cfg: dict) -> pd.DataFrame:
    df = perf.merge(airports[["airport_iata", "airport_name", "city", "state", "region", "latitude", "longitude"]],
                    on="airport_iata", how="left")
    if traffic is not None:
        df = df.merge(traffic, on=["date", "airport_iata"], how="left")
    if weather is not None:
        df = df.merge(weather, on=["date", "airport_iata"], how="left")
    if sched_m is not None and not sched_m.empty:
        df = df.merge(sched_m, on=["date", "airport_iata"], how="left")
    df = add_calendar_features(df, cfg)
    if "delay_rate_pct" not in df.columns:
        df["delay_rate_pct"] = 100 - df["otp_pct"]       # DELAY_RATE_PERCENTAGE (derived, documented)
    ent = list(cfg["entity_cols"])
    df = add_lags(df, ent, "otp_pct", "otp_lag1", 1)
    df = add_lags(df, ent, "otp_pct", "otp_lag12", 12)
    if "airport_traffic" in df:
        df = add_lags(df, ent, "airport_traffic", "airport_traffic_lag1", 1)
    if "cancellation_rate_pct" in df:
        df = add_lags(df, ent, "cancellation_rate_pct", "cancellation_rate_lag1", 1)
    for src, dst in [("precip_mm", "precip_clim"), ("wind_max_kmh", "wind_clim"),
                     ("temp_mean_c", "temp_clim"), ("humidity_pct", "humidity_clim")]:
        if src in df:
            df = add_climatology(df, src, dst)
    if "airport_traffic" in df and df["airport_traffic"].notna().sum() > 10:
        df["activity_category"] = pd.qcut(df["airport_traffic"], 4, labels=["low", "medium", "high", "very_high"], duplicates="drop")
    if "sched_weekly_departures" in df and df["sched_weekly_departures"].notna().sum() > 10:
        df["route_freq_category"] = pd.qcut(df["sched_weekly_departures"], 3, labels=["low", "medium", "high"], duplicates="drop")
    return df.sort_values(["airport_iata", "airline", "date"]).reset_index(drop=True)


def route_network(sched: pd.DataFrame) -> pd.DataFrame:
    """Table C: weekly frequency per directed route and airline (schedule-level)."""
    r = sched.groupby(["origin", "destination", "airline"]).agg(weekly_frequency=("days_per_week", "sum"),
                                                              n_flights=("airline", "size")).reset_index()
    return r


def load_delay_reasons(folder: Path = RAW / "manual") -> pd.DataFrame | None:
    """Table D (airline-year). Expected: year, airline, then one column per reason (share or count)."""
    files = sorted(Path(folder).glob("delay_reasons*.csv"))
    if not files:
        return None
    d = pd.concat([standardise_columns(pd.read_csv(f)) for f in files], ignore_index=True)
    d["airline"] = standardise_airline(d["airline"])
    return d


def predictive_frame(df: pd.DataFrame, cfg: dict, target: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Rows usable for prediction: target observed and at least one month of history (otp_lag1).

    Returns (frame, numeric_features_present, categorical_features_present).
    """
    p2 = cfg["phase2"]
    num = [c for c in p2["numeric"] if c in df.columns and df[c].notna().any()]
    cat = [c for c in p2["categorical"] if c in df.columns and df[c].nunique() > 1]
    n0 = len(df)
    out = df.dropna(subset=[target, "otp_lag1"]).copy()
    log.info("predictive frame: %d of %d rows have target and otp_lag1 (rows without history are not predictable)", len(out), n0)
    return out, num, cat
