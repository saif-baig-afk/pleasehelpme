"""Phase 1: EDA, simple/multiple regression, assumption tests, estimator validation."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..assumption_testing.diagnostics import run_diagnostics
from ..statistical_models.ols import fit_multiple, fit_simple, fit_statistics, interpret_coefficients, summary_frame
from ..utils.config import FIGURES, PROCESSED, ROOT, get_logger, load_config
from ..utils.io import load_frame, save_json, save_table
from ..validation.estimators import cluster_bootstrap, plot_bootstrap, summarise_coefficients, time_aware_cv_coefficients
from ..visualization.eda import coverage_map, plot_delay_reasons, run_eda, state_coverage_visual

log = get_logger(__name__)


def usable(df: pd.DataFrame, cols: list[str], min_share: float = 0.5) -> list[str]:
    """Keep only columns that exist and have >= min_share non-missing values (others are documented as unavailable)."""
    keep, dropped = [], []
    for c in cols:
        if c in df.columns and df[c].notna().mean() >= min_share:
            keep.append(c)
        else:
            dropped.append(c)
    if dropped:
        log.warning("Phase 1: predictors unavailable or >%.0f%% missing, excluded: %s", (1 - min_share) * 100, dropped)
    return keep


def run_phase1() -> dict:
    cfg = load_config(); y = cfg["targets"]["primary"]; p1 = cfg["phase1"]
    df = load_frame(PROCESSED / "airport_airline_month")
    df["date"] = pd.to_datetime(df["date"])
    out: dict = {"n_rows": len(df), "n_airports": int(df.airport_iata.nunique()), "n_airlines": int(df.airline.nunique()),
                 "date_min": str(df.date.min().date()), "date_max": str(df.date.max().date())}

    num = usable(df, p1["numeric"])
    cat = [c for c in p1["categorical"] if c in df.columns and df[c].nunique() > 1]
    out["numeric_predictors"], out["categorical_predictors"] = num, cat
    if not num:
        raise RuntimeError("No usable numeric predictors. Supply traffic/weather/schedule data (README) before Phase 1.")

    # simple predictor: configured one if present, else strongest |corr| (documented in output)
    sp = p1["simple_predictor"] if p1["simple_predictor"] in num else df[num].corrwith(df[y]).abs().idxmax()
    out["simple_predictor"] = sp
    run_eda(df, y, sp)
    try:
        from ..utils.io import load_frame as lf
        coverage_map(lf(PROCESSED / "airport_coverage"))
        sc_path = ROOT / "reports" / "tables" / "state_coverage.csv"
        if sc_path.exists():
            state_coverage_visual(pd.read_csv(sc_path))
    except Exception as exc:  # noqa: BLE001
        log.warning("coverage map skipped: %s", exc)
    try:
        from ..utils.io import load_frame as lf
        ann = lf(PROCESSED / "airline_year_delay_reasons") if (PROCESSED / "airline_year_delay_reasons.parquet").exists() or (PROCESSED / "airline_year_delay_reasons.csv").exists() else None
        mon = lf(PROCESSED / "monthly_delay_reasons") if (PROCESSED / "monthly_delay_reasons.parquet").exists() or (PROCESSED / "monthly_delay_reasons.csv").exists() else None
        plot_delay_reasons(ann, mon)
        if mon is not None and not mon.empty:
            out["reactionary_share_mean_pct"] = float(mon["reactionary_pct"].mean())
    except Exception as exc:  # noqa: BLE001
        log.warning("delay reason plots skipped: %s", exc)

    # ---- simple regression
    sres, sd = fit_simple(df, y, sp)
    stbl = summary_frame(sres, "simple"); save_table(stbl, "simple_regression_coefficients")
    out["simple"] = {**fit_statistics(sres), "equation": f"{y} = {sres.params.iloc[0]:.4f} + {sres.params.iloc[1]:.6f} * {sp}",
                     "pearson_r": float(sd[sp].corr(sd[y])), "n": len(sd)}
    fig, ax = plt.subplots(figsize=(7, 5)); ax.scatter(sd[sp], sd[y], s=8, alpha=.4)
    xs = np.linspace(sd[sp].min(), sd[sp].max(), 100); ax.plot(xs, sres.params.iloc[0] + sres.params.iloc[1] * xs, "r")
    ax.set_title(f"Simple linear regression: OTP vs {sp}"); ax.set_xlabel(sp); ax.set_ylabel("OTP (%)")
    fig.tight_layout(); fig.savefig(FIGURES / "simple_regression_fit.png", dpi=200); plt.close(fig)
    sd_tbl, _, _ = run_diagnostics(sres, sd, [sp], "simple")
    save_table(sd_tbl, "assumptions_simple", index=False)

    # ---- multiple regression (explanatory, contemporaneous)
    res_ols, d, formula = fit_multiple(df, y, num, cat)
    res_hc3, _, _ = fit_multiple(df, y, num, cat, cov_type="HC3")
    res_cl, _, _ = fit_multiple(df, y, num, cat, cov_type="cluster", cluster_col=p1.get("cluster_col", cfg["cluster_col"]))
    save_table(summary_frame(res_ols, "OLS"), "multiple_regression_ols")
    save_table(summary_frame(res_hc3, "HC3"), "multiple_regression_hc3")
    save_table(summary_frame(res_cl, "cluster-by-airport"), "multiple_regression_cluster")
    out["multiple"] = {"formula": formula, "ols": fit_statistics(res_ols), "hc3": fit_statistics(res_hc3), "cluster": fit_statistics(res_cl)}
    out["multiple_interpretation"] = interpret_coefficients(summary_frame(res_cl), y)

    # fixed-effects extension (airport + airline + season fixed effects; omit region because airport_iata nests region)
    fe_cat = [c for c in cat if c != "region"] + ["airport_iata"]
    try:
        res_fe, _, _ = fit_multiple(df, y, num, fe_cat, cov_type="cluster", cluster_col="airport_iata")
        keep = [i for i in res_fe.params.index if not i.startswith("C(Q('airport_iata'))")]
        save_table(summary_frame(res_fe, "airport fixed effects").loc[keep], "multiple_regression_fixed_effects")
        out["fixed_effects"] = fit_statistics(res_fe)
    except Exception as exc:  # noqa: BLE001
        log.warning("fixed-effects extension failed: %s", exc)

    # ---- assumptions (on plain OLS, rows ordered by entity/time for DW)
    sorted_idx = df.loc[d.index].sort_values(["airport_iata", "airline", "date"]).index
    res_sorted, dsorted, _ = fit_multiple(df.loc[sorted_idx], y, num, cat)
    tbl, infl, vif = run_diagnostics(res_sorted, dsorted, num, "multiple")
    save_table(tbl, "assumptions_multiple", index=False); save_table(infl, "influential_observations")
    if not vif.empty:
        save_table(vif, "vif", index=False)
    flagged = df.loc[infl.index[:20].intersection(df.index)]
    save_table(flagged[["date", "airport_iata", "airline", y]], "influential_rows_for_review", index=False)

    # ---- estimator validation
    coefs, fm = time_aware_cv_coefficients(df, y, num, cat, n_splits=cfg["phase2"]["n_splits"])
    save_table(summarise_coefficients(coefs), "cv_coefficient_stability"); save_table(fm, "cv_fold_metrics", index=False)
    boot = cluster_bootstrap(df, y, num, cat, cluster_col=cfg["cluster_col"], reps=cfg["phase2"]["bootstrap_reps"], seed=cfg["seed"])
    bs = summarise_coefficients(boot); save_table(bs, "bootstrap_coefficients")
    plot_bootstrap(boot, num, "multiple")
    out["cv_mean_rmse"] = float(fm["rmse"].mean()); out["cv_std_rmse"] = float(fm["rmse"].std())
    save_json(out, "phase1_results")
    p1_dir = ROOT / "reports" / "phase1"
    p1_dir.mkdir(parents=True, exist_ok=True)
    (p1_dir / "phase1_summary.md").write_text(
        f"# Phase 1 Summary\n- Rows: {out['n_rows']:,} ({out['n_airports']} airports, {out['n_airlines']} airlines, {out['date_min']} to {out['date_max']})\n"
        f"- Simple OLS ({sp}): R2 = {out['simple']['r_squared']:.4f}, p = {out['simple']['f_pvalue']:.3g}\n"
        f"- Multiple OLS (cluster SE): R2 = {out['multiple']['cluster']['r_squared']:.4f}, Adj R2 = {out['multiple']['cluster']['adj_r_squared']:.4f}\n"
        f"- Time-aware CV RMSE: {out['cv_mean_rmse']:.3f} +/- {out['cv_std_rmse']:.3f}\n",
        encoding="utf-8",
    )
    return out
