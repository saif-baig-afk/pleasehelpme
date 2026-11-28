"""Exploratory analysis: descriptive statistics + required charts. Each figure gets a data-driven caption file."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from ..utils.config import FIGURES, get_logger
from ..utils.io import save_table

log = get_logger(__name__)
CAPTIONS: list[dict] = []


def _save(fig, name, interpretation):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(FIGURES / f"{name}.png", dpi=200); plt.close(fig)
    CAPTIONS.append({"figure": f"{name}.png", "interpretation": interpretation})


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes("number")
    t = pd.DataFrame({"mean": num.mean(), "median": num.median(), "mode": num.mode().iloc[0] if len(num) else np.nan,
                      "std": num.std(), "variance": num.var(), "min": num.min(), "max": num.max(),
                      "range": num.max() - num.min(), "Q1": num.quantile(.25), "Q3": num.quantile(.75),
                      "IQR": num.quantile(.75) - num.quantile(.25), "skewness": num.skew(), "kurtosis": num.kurt()})
    save_table(t, "descriptive_numeric")
    for c in ["airline", "airport_iata", "region", "state", "season"]:
        if c in df:
            f = df[c].value_counts(dropna=False).to_frame("count"); f["proportion"] = f["count"] / f["count"].sum()
            save_table(f, f"frequency_{c}")
    return t


def run_eda(df: pd.DataFrame, y: str = "otp_pct", predictor: str | None = None) -> pd.DataFrame:
    sns.set_theme(style="whitegrid")
    CAPTIONS.clear()
    stats_tbl = descriptive_stats(df)
    s = df[y].dropna()

    fig, ax = plt.subplots(figsize=(8, 5)); sns.histplot(s, kde=True, ax=ax)
    ax.set_title("Distribution of on-time performance"); ax.set_xlabel("OTP (%)"); ax.set_ylabel("Number of observations")
    _save(fig, "eda_hist_otp", f"Mean {s.mean():.1f}%, median {s.median():.1f}%, skewness {s.skew():.2f}.")

    fig, ax = plt.subplots(figsize=(8, 5)); sns.kdeplot(data=df, x=y, hue="season" if "season" in df else None, fill=True, common_norm=False, ax=ax)
    ax.set_title("OTP density by season"); ax.set_xlabel("OTP (%)"); ax.set_ylabel("Density")
    _save(fig, "eda_density_season", "Compares the shape of the OTP distribution across Indian seasons.")

    if "season" in df:
        order = ["winter", "summer_premonsoon", "monsoon", "post_monsoon"]
        fig, ax = plt.subplots(figsize=(8, 5)); sns.boxplot(data=df, x="season", y=y, order=[o for o in order if o in df.season.unique()], ax=ax)
        ax.set_title("OTP by season (box plot)"); ax.set_xlabel("Season (IMD definition)"); ax.set_ylabel("OTP (%)")
        m = df.groupby("season")[y].mean()
        _save(fig, "eda_box_season", f"Mean OTP by season: " + ", ".join(f"{k} {v:.1f}%" for k, v in m.items()))
        if "monsoon_flag" in df:
            a, b = df[df.monsoon_flag == 1][y].dropna(), df[df.monsoon_flag == 0][y].dropna()
            if len(a) > 2 and len(b) > 2:
                t, p = stats.ttest_ind(a, b, equal_var=False)
                save_table(pd.DataFrame({"test": ["Welch t-test monsoon vs other"], "t": [t], "p_value": [p], "mean_monsoon": [a.mean()], "mean_other": [b.mean()]}), "monsoon_test", index=False)

    if "airline" in df and df["airline"].nunique() > 1:
        top = df["airline"].value_counts().head(10).index
        fig, ax = plt.subplots(figsize=(10, 5)); sns.violinplot(data=df[df.airline.isin(top)], x="airline", y=y, ax=ax, cut=0)
        ax.set_title("OTP distribution by airline (violin)"); ax.set_xlabel("Airline"); ax.set_ylabel("OTP (%)"); plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        _save(fig, "eda_violin_airline", "Airline-wise OTP spread.")
        m = df.groupby("airline")[y].mean().sort_values()
        fig, ax = plt.subplots(figsize=(8, 5)); m.plot.barh(ax=ax); ax.set_title("Mean OTP by airline"); ax.set_xlabel("Mean OTP (%)"); ax.set_ylabel("Airline")
        _save(fig, "eda_bar_airline", f"Highest: {m.index[-1]} ({m.iloc[-1]:.1f}%); lowest: {m.index[0]} ({m.iloc[0]:.1f}%).")

    if "airport_iata" in df:
        m = df.groupby("airport_iata")[y].agg(["mean", "count"]); m = m[m["count"] >= 6].sort_values("mean")
        sel = pd.concat([m.head(10), m.tail(10)])
        fig, ax = plt.subplots(figsize=(8, 7)); sel["mean"].plot.barh(ax=ax)
        ax.set_title("Airports: 10 lowest and 10 highest mean OTP (>=6 months of data)"); ax.set_xlabel("Mean OTP (%)"); ax.set_ylabel("Airport (IATA)")
        _save(fig, "eda_bar_airport", "Airport-wise comparison; association with sample composition, not an operational ranking claim.")
        save_table(m, "airport_mean_otp")

    mt = df.groupby("date")[y].mean()
    fig, ax = plt.subplots(figsize=(10, 4.5)); ax.plot(mt.index, mt.values, marker="o", ms=3)
    ax.set_title("Monthly mean OTP across observed airports"); ax.set_xlabel("Month"); ax.set_ylabel("Mean OTP (%)")
    _save(fig, "eda_line_monthly", "Monthly trend; composition of observed airports can change over time.")

    if "region" in df and "season" in df:
        p = df.pivot_table(index="region", columns="season", values=y, aggfunc="count").fillna(0)
        p_pct = p.div(p.sum(axis=1), axis=0) * 100
        fig, ax = plt.subplots(figsize=(8, 5)); p_pct.plot.bar(stacked=True, ax=ax)
        ax.set_title("Observation share by region and season (stacked)"); ax.set_xlabel("Region"); ax.set_ylabel("Share of observations (%)")
        ax.legend(title="Season", bbox_to_anchor=(1.02, 1), loc="upper left")
        _save(fig, "eda_stacked_region_season", "Stacked seasonal composition across Indian regions.")

    num = [c for c in ["otp_pct", "airport_traffic", "cancellation_rate_pct", "precip_mm", "wind_max_kmh", "temp_mean_c", "humidity_pct", "sched_weekly_departures"] if c in df and df[c].notna().sum() > 10]
    if len(num) >= 3:
        fig, ax = plt.subplots(figsize=(8, 7)); sns.heatmap(df[num].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Correlation heatmap"); _save(fig, "eda_corr_heatmap", "Pairwise Pearson correlations (association only).")
        g = sns.pairplot(df[num].dropna().sample(min(1500, len(df)), random_state=0), corner=True, plot_kws={"s": 8, "alpha": .4})
        g.fig.suptitle("Pair plot of key variables", y=1.02); g.fig.savefig(FIGURES / "eda_pairplot.png", dpi=150); plt.close(g.fig)
        CAPTIONS.append({"figure": "eda_pairplot.png", "interpretation": "Visual check of linear vs non-linear relationships."})
    if predictor and predictor in df:
        d = df[[predictor, y]].dropna(); r, p = stats.pearsonr(d[predictor], d[y])
        fig, ax = plt.subplots(figsize=(7, 5)); sns.regplot(data=d, x=predictor, y=y, scatter_kws={"s": 8, "alpha": .4}, line_kws={"color": "red"}, ax=ax)
        ax.set_title(f"OTP vs {predictor}"); ax.set_xlabel(predictor); ax.set_ylabel("OTP (%)")
        _save(fig, "eda_scatter_predictor", f"Pearson r = {r:.3f} (p = {p:.3g}, n = {len(d)}).")

    q1, q3 = s.quantile(.25), s.quantile(.75); iqr = q3 - q1
    out = df[(df[y] < q1 - 1.5 * iqr) | (df[y] > q3 + 1.5 * iqr)]
    save_table(out.head(500), "outliers_otp_iqr", index=False)
    fig, ax = plt.subplots(figsize=(8, 3)); sns.boxplot(x=s, ax=ax); ax.set_title(f"OTP outliers (IQR rule): {len(out)} flagged, none removed"); ax.set_xlabel("OTP (%)")
    _save(fig, "eda_outliers_otp", "Outliers are flagged for review, not deleted.")
    pd.DataFrame(CAPTIONS).to_csv(FIGURES.parent / "tables" / "figure_interpretations.csv", index=False)
    return stats_tbl


def coverage_map(cov: pd.DataFrame) -> None:
    """Interactive Plotly map of airports coloured by what evidence exists (never implies coverage that is absent)."""
    import plotly.express as px
    c = cov.dropna(subset=["latitude", "longitude"]).copy()
    c["coverage"] = np.select([c.has_performance_obs, c.has_schedule_obs, c.has_weather_obs], ["Performance observed", "Schedules only", "Weather only"], "No usable records")
    fig = px.scatter_geo(c, lat="latitude", lon="longitude", color="coverage", hover_name="airport_name",
                         hover_data=["airport_iata", "state"], scope="asia", title="Indian airports by data coverage")
    fig.update_geos(lonaxis_range=[67, 98], lataxis_range=[6, 38])
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.write_html(FIGURES / "map_airport_coverage.html")
    try:
        fig.write_image(FIGURES / "map_airport_coverage.png", scale=2)   # needs kaleido; optional
    except Exception:  # noqa: BLE001
        pass


def state_coverage_visual(state_cov: pd.DataFrame) -> None:
    """Visual summary of airport, schedule, weather, and performance coverage across all 36 Indian states/UTs."""
    sc = state_cov.sort_values("airports_in_reference", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 9))
    y_pos = np.arange(len(sc))
    ax.barh(y_pos, sc["airports_in_reference"], color="#cbd5e1", label="Airports in reference")
    ax.barh(y_pos, sc["airports_with_schedules"], color="#60a5fa", label="With schedule records")
    ax.barh(y_pos, sc["airports_with_weather"], color="#34d399", label="With weather records")
    ax.barh(y_pos, sc["airports_with_performance"], color="#ef4444", label="With DGCA OTP records")
    ax.set_yticks(y_pos); ax.set_yticklabels(sc["state"], fontsize=8)
    ax.set_xlabel("Number of airports"); ax.set_title("State and UT aviation data coverage (36 entities)")
    ax.legend(loc="lower right")
    _save(fig, "eda_state_coverage", "Shows all 36 Indian states/UTs and where OTP, schedule, and weather observations exist.")
    pd.DataFrame(CAPTIONS).to_csv(FIGURES.parent / "tables" / "figure_interpretations.csv", index=False)


def plot_delay_reasons(annual_df: pd.DataFrame | None, monthly_df: pd.DataFrame | None) -> None:
    """Plot Butterfly Effect delay-reason breakdowns (annual airline-level + monthly national DGCA)."""
    if annual_df is not None and not annual_df.empty:
        reason_cols = [c for c in ["reactionary", "atc", "operational", "weather", "technical",
                                   "passenger_baggage", "airport", "ramp", "misc"] if c in annual_df.columns]
        if reason_cols:
            agg = annual_df.groupby("airline")[reason_cols].sum()
            share = agg.div(agg.sum(axis=1), axis=0) * 100
            share = share.sort_values("reactionary", ascending=True)
            fig, ax = plt.subplots(figsize=(10, 5.5))
            share.plot.barh(stacked=True, ax=ax, colormap="tab20")
            ax.set_title("Airline-wise delay reasons share (2021-2023 DGCA/Rajya Sabha)")
            ax.set_xlabel("Share of delayed flights (%)"); ax.set_ylabel("Airline")
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
            _save(fig, "eda_delay_reasons_annual",
                  f"Reactionary delays are the single largest delay category across airlines (overall {agg['reactionary'].sum() / agg.values.sum() * 100:.1f}%).")
            save_table(share.round(2), "delay_reasons_airline_shares")

    if monthly_df is not None and not monthly_df.empty:
        m = monthly_df.sort_values("date").copy()
        cols = [c for c in ["reactionary_pct", "atc_pct", "ops_pct", "weather_pct", "tech_pct"] if c in m.columns]
        if cols:
            fig, ax = plt.subplots(figsize=(11, 4.8))
            for c in cols:
                ax.plot(m["date"], m[c], label=c.replace("_pct", "").title(), lw=1.6)
            ax.set_title("Monthly national delay-reason shares (DGCA 2019-2026)")
            ax.set_xlabel("Month"); ax.set_ylabel("Share of delays (%)"); ax.legend(ncol=5, fontsize=8)
            _save(fig, "eda_delay_reasons_monthly",
                  f"Mean monthly reactionary delay share is {m['reactionary_pct'].mean():.1f}% (range {m['reactionary_pct'].min():.0f}%-{m['reactionary_pct'].max():.0f}%).")
    pd.DataFrame(CAPTIONS).to_csv(FIGURES.parent / "tables" / "figure_interpretations.csv", index=False)
