"""Cleaning and standardisation. Every operation is appended to the cleaning log (never silent)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.config import RAW, INTERIM, get_logger

log = get_logger(__name__)

AIRLINE_ALIASES = {
    "indigo": "IndiGo", "interglobe aviation": "IndiGo", "6e": "IndiGo",
    "air india": "Air India", "ai": "Air India", "air india (domestic)": "Air India", "air india (dom)": "Air India",
    "air india group": "Air India Group",
    "air india express": "Air India Express", "ix": "Air India Express",
    "aix connect": "AIX Connect",
    "vistara": "Vistara", "uk": "Vistara", "spicejet": "SpiceJet", "spice jet": "SpiceJet", "sg": "SpiceJet",
    "akasa air": "Akasa Air", "akasa": "Akasa Air", "qp": "Akasa Air",
    "go first": "Go First", "goair": "Go First", "go air": "Go First", "g8": "Go First",
    "airasia india": "AirAsia India", "air asia india": "AirAsia India", "air asia": "AirAsia India", "i5": "AirAsia India",
    "alliance air": "Alliance Air", "9i": "Alliance Air", "flybig": "Fly Big", "fly big": "Fly Big", "s9": "Fly Big",
    "star air": "Star Air", "s5": "Star Air", "indiaone air": "IndiaOne Air", "fly91": "Fly91", "ic": "Indian Airlines",
    "jet airways": "Jet Airways", "jet airways + jetlite": "Jet Airways", "trujet": "TruJet", "tru jet": "TruJet",
}

# Verified Indian schedule city-name -> primary commercial IATA code (handles HF Air-Clean.csv city labels)
CITY_TO_IATA = {
    "aizwal": "AJL", "aizawl": "AJL", "bagdogra": "IXB", "bathinda": "BUP", "cooch-behar": "COH",
    "dehradun": "DED", "delhi": "DEL", "new delhi": "DEL", "goa": "GOI", "hubli": "HBX", "leh": "IXL",
    "hyderabad": "HYD", "jaisalmer": "JSA", "jharsuguda": "JRG", "kalaburgi (gulbarga)": "GBI",
    "kannur international airport": "CNN", "kannur": "CNN", "kishangarh": "KQH", "kullu": "KUU",
    "ludhiana": "LUH", "mihan": "NAG", "nagpur": "NAG", "mangalore": "IXE", "nasik": "ISK", "nashik": "ISK",
    "passighat": "IXT", "pasighat": "IXT", "pithoragarh": "PGH", "pondicherry": "PNY",
    "rajahmundry": "RJA", "rajkot": "RAJ", "shimla": "SLV", "shirdi": "SAG", "shirdi airport": "SAG",
    "tezpur": "TEZ", "tuticorin": "TCR", "vidyanagar": "VDY", "allahabad": "IXD", "prayagraj": "IXD",
    "calicut": "CCJ", "kozhikode": "CCJ", "bengaluru": "BLR", "bangalore": "BLR",
    "mumbai": "BOM", "bombay": "BOM", "chennai": "MAA", "madras": "MAA", "kolkata": "CCU", "calcutta": "CCU",
}


class CleaningLog:
    """Collects (step, dataset, rows_before, rows_after, detail) so nothing is removed silently."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, step: str, dataset: str, before: int, after: int, detail: str = "") -> None:
        self.rows.append({"step": step, "dataset": dataset, "rows_before": before, "rows_after": after,
                          "rows_removed": before - after, "detail": detail})
        log.info("[clean] %s | %s | %d -> %d | %s", dataset, step, before, after, detail)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"[^0-9a-zA-Z]+", "_", c.strip()).strip("_").lower() for c in df.columns]
    return df


def standardise_airline(s: pd.Series) -> pd.Series:
    key = s.astype("string").str.strip().str.lower()
    mapped = key.map(AIRLINE_ALIASES)
    # unknown names are kept (title-cased) rather than dropped
    return mapped.fillna(s.astype("string").str.strip().str.title())


def standardise_iata(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.upper()


# ---------------------------------------------------------------- performance table (target-level data)
REQUIRED_PERF = ["year", "month", "airport_iata", "otp_pct"]


def load_performance(clog: CleaningLog, folder: Path = RAW / "dgca_extracted", interim_dir: Path = INTERIM) -> pd.DataFrame:
    """Load verified DGCA-derived monthly OTP files that follow docs/DATA_TEMPLATE.md.

    Required columns: year, month, airport_iata, otp_pct. Optional: airline, flights, cancellation_rate_pct.
    """
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files in {folder}. Convert the DGCA monthly reports into the template in docs/DATA_TEMPLATE.md first. "
            "The project will not invent performance data.")
    frames = []
    for f in files:
        d = standardise_columns(pd.read_csv(f))
        missing = [c for c in REQUIRED_PERF if c not in d.columns]
        if missing:
            raise ValueError(f"{f.name} is missing required columns: {missing}")
        d["source_file"] = f.name
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    n0 = len(df)
    if "airline" not in df.columns:
        df["airline"] = "ALL"
    df["airline"] = standardise_airline(df["airline"].fillna("ALL"))
    df["airport_iata"] = standardise_iata(df["airport_iata"])
    df["otp_pct"] = pd.to_numeric(df["otp_pct"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["month"] = pd.to_numeric(df["month"], errors="coerce")

    bad = df["otp_pct"].isna() | ~df["otp_pct"].between(0, 100) | df["year"].isna() | ~df["month"].between(1, 12) | df["airport_iata"].isna()
    Path(interim_dir).mkdir(parents=True, exist_ok=True)
    df[bad].to_csv(Path(interim_dir) / "rejected_performance_rows.csv", index=False)  # kept for inspection
    df = df[~bad].copy()
    clog.add("drop invalid rows (otp outside 0-100, bad date/airport)", "performance", n0, len(df),
             f"rejected rows saved to {Path(interim_dir).name}/rejected_performance_rows.csv")

    df["date"] = pd.to_datetime(dict(year=df["year"].astype(int), month=df["month"].astype(int), day=1))
    n1 = len(df)
    df = df.drop_duplicates(subset=["date", "airport_iata", "airline"], keep="first")
    clog.add("drop duplicate (date, airport, airline)", "performance", n1, len(df))
    return df.sort_values(["airport_iata", "airline", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------- traffic
def load_traffic(clog: CleaningLog, folder: Path = RAW / "manual") -> pd.DataFrame | None:
    """Optional airport-month traffic (AAI/DGCA via dataful.in etc.). Columns: year, month, airport_iata, passengers and/or aircraft_movements."""
    files = sorted(Path(folder).glob("airport_traffic*.csv"))
    if not files:
        log.warning("No airport_traffic*.csv found in %s - traffic features will be absent.", folder)
        return None
    d = pd.concat([standardise_columns(pd.read_csv(f)) for f in files], ignore_index=True)
    d["airport_iata"] = standardise_iata(d["airport_iata"])
    d["date"] = pd.to_datetime(dict(year=d["year"].astype(int), month=d["month"].astype(int), day=1))
    traffic_col = "passengers" if "passengers" in d.columns else "aircraft_movements"
    d["airport_traffic"] = pd.to_numeric(d[traffic_col], errors="coerce")
    d.attrs["traffic_measure"] = traffic_col
    n = len(d)
    d = d.drop_duplicates(["date", "airport_iata"])
    clog.add("drop duplicate airport-month traffic rows", "traffic", n, len(d), f"airport_traffic = {traffic_col}")
    return d[["date", "airport_iata", "airport_traffic"]]


# ---------------------------------------------------------------- weather
def monthly_weather(folder: Path = RAW / "open_meteo", fallback_folder: Path = RAW / "nasa_power") -> pd.DataFrame | None:
    files = [f for f in Path(folder).glob("*.csv") if f.name != "failed.csv"]
    seen_codes = {f.stem.upper() for f in files}
    if Path(fallback_folder).exists():
        for f in sorted(Path(fallback_folder).glob("*.csv")):
            if f.stem.upper() not in seen_codes:
                files.append(f)
                seen_codes.add(f.stem.upper())
    if not files:
        log.warning("No weather files in %s or %s", folder, fallback_folder)
        return None
    out = []
    for f in files:
        d = pd.read_csv(f, parse_dates=["time"])
        d["date"] = d["time"].dt.to_period("M").dt.to_timestamp()
        g = d.groupby("date").agg(
            temp_mean_c=("temperature_2m_mean", "mean"), precip_mm=("precipitation_sum", "sum"),
            wind_max_kmh=("wind_speed_10m_max", "max"),
            humidity_pct=("relative_humidity_2m_mean", "mean") if "relative_humidity_2m_mean" in d else ("temperature_2m_mean", lambda x: np.nan),
            cloud_pct=("cloud_cover_mean", "mean") if "cloud_cover_mean" in d else ("temperature_2m_mean", lambda x: np.nan),
            rainy_days=("precipitation_sum", lambda x: int((x >= 2.5).sum())),
        ).reset_index()
        g["airport_iata"] = f.stem.upper()
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- schedules
def _parse_days(v) -> int:
    """Number of operating days per week from values like '1234567', '[1,3,5]' or 'Mon,Wed'."""
    if pd.isna(v):
        return np.nan
    s = str(v)
    digits = set(re.findall(r"[1-7]", s))
    if digits:
        return len(digits)
    names = set(re.findall(r"mon|tue|wed|thu|fri|sat|sun", s.lower()))
    return len(names) if names else np.nan


def _hour(v):
    t = pd.to_datetime(v, errors="coerce", format="mixed")
    return t.dt.hour if hasattr(t, "dt") else np.nan


def _resolve_schedule_iata(series: pd.Series, airports: pd.DataFrame | None = None) -> pd.Series:
    """Map city names (e.g. 'Delhi', 'Goa') or raw codes in schedules to verified 3-letter IATA codes."""
    city_map = dict(CITY_TO_IATA)
    if airports is not None and {"city", "airport_iata"}.issubset(airports.columns):
        counts = airports.dropna(subset=["city", "airport_iata"]).groupby(airports["city"].str.strip().str.lower())["airport_iata"].nunique()
        unique_cities = set(counts[counts == 1].index)
        for _, r in airports.dropna(subset=["city", "airport_iata"]).iterrows():
            k = str(r["city"]).strip().lower()
            if k in unique_cities and k not in city_map:
                city_map[k] = str(r["airport_iata"]).strip().upper()
    s = series.astype("string").str.strip()
    mapped = s.str.lower().map(city_map)
    is_iata = s.str.fullmatch(r"[A-Z]{3}").fillna(False)
    return mapped.fillna(s.where(is_iata)).str.upper()


def load_schedules(clog: CleaningLog, folder: Path = RAW / "hf_schedule", airports: pd.DataFrame | None = None) -> pd.DataFrame | None:
    files = [p for p in Path(folder).rglob("*") if p.suffix.lower() in {".csv", ".parquet", ".json", ".jsonl"}]
    if not files:
        log.warning("No schedule files in %s", folder)
        return None
    frames = []
    for p in files:
        if p.suffix.lower() == ".csv":
            frames.append(pd.read_csv(p))
        elif p.suffix.lower() == ".parquet":
            frames.append(pd.read_parquet(p))
        else:
            frames.append(pd.read_json(p, lines=p.suffix.lower() == ".jsonl"))
    d = standardise_columns(pd.concat(frames, ignore_index=True))
    ren = {"flightnumber": "flight_number", "days_of_week": "days_of_week", "daysofweek": "days_of_week"}
    d = d.rename(columns=ren)
    need = {"airline", "origin", "destination"}
    if not need.issubset(d.columns):
        raise ValueError(f"Schedule data lacks columns {need - set(d.columns)}; found {list(d.columns)}")
    n0 = len(d)
    d = d.drop_duplicates()
    clog.add("drop exact duplicate schedule rows", "schedules", n0, len(d))
    d["airline"] = standardise_airline(d["airline"])
    d["origin_raw"] = d["origin"].astype("string").str.strip()
    d["destination_raw"] = d["destination"].astype("string").str.strip()
    d["origin"] = _resolve_schedule_iata(d["origin"], airports)
    d["destination"] = _resolve_schedule_iata(d["destination"], airports)
    unmapped = int(d["origin"].isna().sum() + d["destination"].isna().sum())
    clog.add("map schedule city names to IATA codes", "schedules", len(d), len(d), f"{unmapped} unmapped endpoints left NaN")
    d["days_per_week"] = d["days_of_week"].map(_parse_days) if "days_of_week" in d else np.nan
    dep_col = next((c for c in d.columns if "departure" in c and "time" in c), None)
    d["dep_hour"] = _hour(d[dep_col]) if dep_col else np.nan
    for c in ("valid_from", "validfrom"):
        if c in d.columns:
            d["valid_from"] = pd.to_datetime(d[c], errors="coerce")
    for c in ("valid_to", "validto"):
        if c in d.columns:
            d["valid_to"] = pd.to_datetime(d[c], errors="coerce")
    if "valid_from" in d and "valid_to" in d:
        inv = (d["valid_from"] > d["valid_to"]).sum()
        clog.add("flag valid_from > valid_to (kept, excluded from monthly expansion)", "schedules", len(d), len(d), f"{inv} inconsistent rows")
    return d


def schedule_monthly(sched: pd.DataFrame, months: pd.DatetimeIndex, peak_hours) -> pd.DataFrame:
    """Per origin airport and month: scheduled weekly departures and share in peak hours.

    This is SCHEDULED activity, never actual performance.
    """
    s = sched.dropna(subset=["valid_from", "valid_to", "days_per_week"]).copy()
    s = s[s["valid_from"] <= s["valid_to"]]
    peak = np.zeros(len(s), dtype=bool)
    for lo, hi in peak_hours:
        peak |= ((s["dep_hour"] >= lo) & (s["dep_hour"] < hi)).to_numpy()
    s["peak_dep"] = s["days_per_week"] * peak.astype(float)
    out = []
    for m in months:
        end = m + pd.offsets.MonthEnd(0)
        a = s[(s["valid_from"] <= end) & (s["valid_to"] >= m)]
        if a.empty:
            continue
        g = a.groupby("origin", as_index=False).agg(
            sched_weekly_departures=("days_per_week", "sum"),
            peak_dep=("peak_dep", "sum"),
        )
        g["peak_share"] = g["peak_dep"] / g["sched_weekly_departures"].clip(lower=1)
        g["date"] = m
        out.append(g[["origin", "date", "sched_weekly_departures", "peak_share"]].rename(columns={"origin": "airport_iata"}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["airport_iata", "date", "sched_weekly_departures", "peak_share"])
