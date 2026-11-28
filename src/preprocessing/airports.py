"""Airport reference table (OurAirports) + state/UT reference + coverage classification."""
from __future__ import annotations

import pandas as pd

# ISO 3166-2:IN code -> (state/UT name, region)
STATES = {
    "AN": ("Andaman and Nicobar Islands", "Islands"), "AP": ("Andhra Pradesh", "South"),
    "AR": ("Arunachal Pradesh", "North-East"), "AS": ("Assam", "North-East"),
    "BR": ("Bihar", "East"), "CH": ("Chandigarh", "North"), "CG": ("Chhattisgarh", "Central"), "CT": ("Chhattisgarh", "Central"),
    "DH": ("Dadra and Nagar Haveli and Daman and Diu", "West"), "DL": ("Delhi", "North"),
    "GA": ("Goa", "West"), "GJ": ("Gujarat", "West"), "HR": ("Haryana", "North"),
    "HP": ("Himachal Pradesh", "North"), "JK": ("Jammu and Kashmir", "North"),
    "JH": ("Jharkhand", "East"), "KA": ("Karnataka", "South"), "KL": ("Kerala", "South"),
    "LA": ("Ladakh", "North"), "LD": ("Lakshadweep", "Islands"), "MP": ("Madhya Pradesh", "Central"),
    "MH": ("Maharashtra", "West"), "MM": ("Maharashtra", "West"), "MN": ("Manipur", "North-East"), "ML": ("Meghalaya", "North-East"),
    "MZ": ("Mizoram", "North-East"), "NL": ("Nagaland", "North-East"), "OD": ("Odisha", "East"),
    "OR": ("Odisha", "East"), "PY": ("Puducherry", "South"), "PB": ("Punjab", "North"),
    "RJ": ("Rajasthan", "North"), "SK": ("Sikkim", "North-East"), "TN": ("Tamil Nadu", "South"),
    "TG": ("Telangana", "South"), "TS": ("Telangana", "South"), "TR": ("Tripura", "North-East"),
    "UP": ("Uttar Pradesh", "North"), "UT": ("Uttarakhand", "North"), "UK": ("Uttarakhand", "North"),
    "WB": ("West Bengal", "East"),
}


def state_reference() -> pd.DataFrame:
    """All 28 states + 8 UTs (36 entities) - the geographic reference system."""
    df = pd.DataFrame(STATES.values(), columns=["state", "region"]).drop_duplicates("state")
    return df.sort_values("state").reset_index(drop=True)


def build_airport_reference(ourairports_csv) -> pd.DataFrame:
    """Indian airports that have an IATA code, with state/region from the ISO region field.

    Rows whose ISO region cannot be mapped keep state=NaN (they are reported, not dropped or guessed).
    """
    a = pd.read_csv(ourairports_csv)
    a = a[(a["iso_country"] == "IN") & a["iata_code"].notna()].copy()
    a["state_code"] = a["iso_region"].str.split("-").str[1]
    a["state"] = a["state_code"].map(lambda c: STATES.get(c, (None, None))[0])
    a["region"] = a["state_code"].map(lambda c: STATES.get(c, (None, None))[1])
    cols = {"name": "airport_name", "iata_code": "airport_iata",
            "municipality": "city", "latitude_deg": "latitude", "longitude_deg": "longitude", "type": "airport_type"}
    if "icao_code" in a.columns:
        a["icao_code"] = a["icao_code"].fillna(a["ident"])
    else:
        cols["ident"] = "icao_code"
    out = a.rename(columns=cols)[["airport_name", "airport_iata", "icao_code", "city", "state", "region",
                                  "latitude", "longitude", "airport_type", "scheduled_service"]]
    return out.drop_duplicates("airport_iata").reset_index(drop=True)


def coverage_table(airports: pd.DataFrame, perf_airports, sched_airports, weather_airports, traffic_states=()) -> pd.DataFrame:
    """The five coverage categories required by the brief, per airport."""
    t = airports.copy()
    t["has_performance_obs"] = t["airport_iata"].isin(set(perf_airports))
    t["has_schedule_obs"] = t["airport_iata"].isin(set(sched_airports))
    t["has_weather_obs"] = t["airport_iata"].isin(set(weather_airports))
    t["state_has_traffic_obs"] = t["state"].isin(set(traffic_states))
    t["no_usable_records"] = ~(t["has_performance_obs"] | t["has_schedule_obs"] | t["has_weather_obs"])
    return t


def state_coverage(states: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    g = cov.groupby("state").agg(airports_in_reference=("airport_iata", "nunique"),
                                 airports_with_performance=("has_performance_obs", "sum"),
                                 airports_with_schedules=("has_schedule_obs", "sum"),
                                 airports_with_weather=("has_weather_obs", "sum")).reset_index()
    return states.merge(g, on="state", how="left").fillna({"airports_in_reference": 0, "airports_with_performance": 0,
                                                            "airports_with_schedules": 0, "airports_with_weather": 0})
