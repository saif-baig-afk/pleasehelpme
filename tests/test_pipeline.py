import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import clip_pct, regression_metrics
from src.feature_engineering.build import add_calendar_features, add_climatology, add_lags, predictive_frame
from src.preprocessing.clean import CleaningLog, _parse_days, load_performance, standardise_airline, standardise_columns
from src.utils.config import load_config
from src.utils.splits import temporal_split

ENT = ["airport_iata", "airline"]


def test_config_loads():
    assert load_config()["targets"]["primary"] == "otp_pct"


def test_column_standardisation():
    assert list(standardise_columns(pd.DataFrame(columns=["Flight Number", "OTP (%)"])).columns) == ["flight_number", "otp"]


def test_airline_mapping_keeps_unknown():
    s = standardise_airline(pd.Series(["indigo", "6E", "Brand New Air"]))
    assert list(s) == ["IndiGo", "IndiGo", "Brand New Air"]


def test_parse_days():
    assert _parse_days("1234567") == 7 and _parse_days("[1,3,5]") == 3 and _parse_days("Mon,Wed") == 2 and np.isnan(_parse_days(None))


def test_loader_refuses_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_performance(CleaningLog(), tmp_path)   # never invents data


def test_loader_rejects_invalid_and_dedups(tmp_path):
    pd.DataFrame({"year": [2023, 2023, 2023, 2023], "month": [1, 1, 2, 13], "airport_iata": ["blr", "BLR", "BLR", "BLR"],
                  "otp_pct": [80, 80, 130, 70]}).to_csv(tmp_path / "x.csv", index=False)
    cl = CleaningLog(); d = load_performance(cl, tmp_path, interim_dir=tmp_path)
    assert len(d) == 1 and d.airport_iata.iloc[0] == "BLR"
    assert len(cl.to_frame()) == 2     # both operations logged


def test_temporal_split_no_leakage(panel):
    tr, te = temporal_split(panel, "date", 0.2)
    assert tr.date.max() < te.date.min() and len(tr) + len(te) == len(panel)


def test_lag_is_exact_calendar_lag_and_gap_safe(panel):
    gappy = panel.drop(panel[(panel.date == "2019-03-01")].index)
    out = add_lags(gappy, ENT, "otp_pct", "otp_lag1", 1)
    row = out[(out.date == "2019-04-01") & (out.airport_iata == "AAA") & (out.airline == "IndiGo")]
    assert row.otp_lag1.isna().all()    # March missing -> no fake lag
    row = out[(out.date == "2019-03-01")]
    assert row.empty


def test_lag_values(panel):
    out = add_lags(panel, ENT, "otp_pct", "otp_lag12", 12)
    a = panel[(panel.airport_iata == "AAA") & (panel.airline == "IndiGo")].set_index("date").otp_pct
    b = out[(out.airport_iata == "AAA") & (out.airline == "IndiGo")].set_index("date").otp_lag12
    assert b["2020-05-01"] == a["2019-05-01"]


def test_climatology_uses_only_past_years(panel):
    df = add_calendar_features(panel, load_config())
    out = add_climatology(df, "precip_mm", "precip_clim")
    first_year = out[out.year == out.year.min()]
    assert first_year.precip_clim.isna().all()          # nothing earlier exists
    r = out[(out.airport_iata == "AAA") & (out.date == "2021-06-01")].precip_clim.iloc[0]
    past = df[(df.airport_iata == "AAA") & (df.month == 6) & (df.year < 2021)].drop_duplicates("date").precip_mm.mean()
    assert r == pytest.approx(past)


def test_calendar_features(panel):
    d = add_calendar_features(panel, load_config())
    assert set(d[d.month == 7].season) == {"monsoon"} and set(d[d.month == 1].season) == {"winter"}
    assert d.weekend_days.between(8, 10).all()


def test_predictive_frame_needs_history(panel):
    cfg = load_config(); df = add_calendar_features(panel, cfg); df = add_lags(df, ENT, "otp_pct", "otp_lag1", 1)
    f, num, cat = predictive_frame(df, cfg, "otp_pct")
    assert f.otp_lag1.notna().all() and len(f) < len(df)


def test_metrics_clip_and_known_values():
    assert clip_pct([-5, 50, 120]).tolist() == [0, 50, 100]
    m = regression_metrics([10, 20, 30], [10, 20, 30], 1)
    assert m["R2"] == 1 and m["RMSE"] == 0


def test_feature_selection_and_models_run(panel):
    from src.feature_selection.selectors import run_all_selectors
    cfg = load_config(); df = add_calendar_features(panel, cfg); df = add_lags(df, ENT, "otp_pct", "otp_lag1", 1).dropna(subset=["otp_lag1"])
    tr, te = temporal_split(df, "date", 0.2)
    scores, sel = run_all_selectors(tr, "otp_pct", ["otp_lag1", "airport_traffic", "precip_mm"], ["airline"], k=3)
    assert "votes" in sel and len(scores) == len(sel)


def test_report_refuses_without_outputs(monkeypatch, tmp_path):
    from src.evaluation import report
    monkeypatch.setattr(report, "METRICS", tmp_path)
    with pytest.raises(RuntimeError):
        report.build_report()


def test_ols_and_diagnostics(panel):
    pytest.importorskip("statsmodels")
    from src.statistical_models.ols import fit_multiple, fit_simple
    res, d = fit_simple(panel, "otp_pct", "airport_traffic")
    assert 0 <= res.rsquared <= 1
    res, d, _ = fit_multiple(panel, "otp_pct", ["airport_traffic", "precip_mm"], ["airline"], cov_type="cluster", cluster_col="airport_iata")
    assert res.cov_type == "cluster"


def test_bootstrap_shapes(panel):
    pytest.importorskip("patsy")
    from src.validation.estimators import cluster_bootstrap
    b = cluster_bootstrap(panel, "otp_pct", ["airport_traffic"], ["airline"], reps=20)
    assert len(b) == 20 and "Q('airport_traffic')" in b.columns


def test_airport_reference_and_iso_regions(tmp_path):
    from src.preprocessing.airports import build_airport_reference, coverage_table, state_coverage, state_reference
    csv = tmp_path / "airports.csv"
    pd.DataFrame([
        {"iso_country": "IN", "iata_code": "BOM", "ident": "VABB", "icao_code": "VABB", "name": "Mumbai",
         "municipality": "Mumbai", "iso_region": "IN-MM", "latitude_deg": 19.09, "longitude_deg": 72.87, "type": "large_airport", "scheduled_service": "yes"},
        {"iso_country": "IN", "iata_code": "RPR", "ident": "VARP", "icao_code": "VARP", "name": "Raipur",
         "municipality": "Raipur", "iso_region": "IN-CT", "latitude_deg": 21.18, "longitude_deg": 81.74, "type": "medium_airport", "scheduled_service": "yes"},
    ]).to_csv(csv, index=False)
    ref = build_airport_reference(csv)
    assert list(ref.columns).count("icao_code") == 1
    assert ref.loc[ref.airport_iata == "BOM", "state"].iloc[0] == "Maharashtra"
    assert ref.loc[ref.airport_iata == "RPR", "state"].iloc[0] == "Chhattisgarh"
    states = state_reference()
    assert len(states) == 36
    cov = coverage_table(ref, ["BOM"], ["BOM", "RPR"], ["BOM"], ["Maharashtra"])
    sc = state_coverage(states, cov)
    assert int(sc.loc[sc.state == "Maharashtra", "airports_with_performance"].iloc[0]) == 1


def test_audit_decide_and_schedule_city_mapping(tmp_path):
    from src.preprocessing.audit import decide
    from src.preprocessing.clean import load_schedules
    assert decide(0.0, 100, True, True)[0] == "Accepted"
    assert decide(0.0, 100, False, True)[0] == "Rejected"
    assert decide(0.0, 100, True, False)[0] == "Accepted with limitations"
    pd.DataFrame({
        "airline": ["IndiGo"], "origin": ["Delhi"], "destination": ["Goa"],
        "daysOfWeek": ["1234567"], "scheduledDepartureTime": ["08:00"],
        "validFrom": ["2023-01-01"], "validTo": ["2023-12-31"]
    }).to_csv(tmp_path / "sched.csv", index=False)
    s = load_schedules(CleaningLog(), tmp_path)
    assert s.origin.iloc[0] == "DEL" and s.destination.iloc[0] == "GOI"


def test_monthly_weather_and_ridge_lasso(tmp_path, panel):
    from src.preprocessing.clean import monthly_weather
    from src.machine_learning.models import ridge_lasso_study
    pd.DataFrame({
        "time": ["2023-01-01", "2023-01-02"], "temperature_2m_mean": [20.0, 22.0],
        "precipitation_sum": [0.0, 5.0], "wind_speed_10m_max": [10.0, 15.0],
        "relative_humidity_2m_mean": [60.0, 70.0], "cloud_cover_mean": [20.0, 40.0],
    }).to_csv(tmp_path / "DEL.csv", index=False)
    mw = monthly_weather(tmp_path, tmp_path / "none")
    assert mw.airport_iata.iloc[0] == "DEL" and int(mw.rainy_days.iloc[0]) == 1
    cfg = load_config()
    df = add_calendar_features(panel, cfg)
    df = add_lags(df, ENT, "otp_pct", "otp_lag1", 1).dropna(subset=["otp_lag1"])
    alphas, coefs = ridge_lasso_study(df, "otp_pct", ["otp_lag1", "airport_traffic", "precip_mm"], ["airline"], n_splits=3)
    assert alphas["ridge_alpha"] > 0 and "LASSO_eliminated" in coefs.columns


def test_report_generation_with_fixtures(monkeypatch, tmp_path):
    from src.evaluation import report
    tdir, mdir, fdir, odir = tmp_path / "tables", tmp_path / "metrics", tmp_path / "figures", tmp_path / "out"
    tdir.mkdir(); mdir.mkdir(); fdir.mkdir()
    monkeypatch.setattr(report, "TABLES", tdir)
    monkeypatch.setattr(report, "METRICS", mdir)
    monkeypatch.setattr(report, "FIGURES", fdir)
    monkeypatch.setattr(report, "OUT", odir)
    p1 = {"n_rows": 10, "n_airports": 2, "n_airlines": 2, "date_min": "2023-01-01", "date_max": "2023-12-01",
          "simple_predictor": "airport_traffic", "cv_mean_rmse": 5.0, "cv_std_rmse": 1.0,
          "simple": {"equation": "y=1+2x", "n": 10, "r_squared": 0.5, "adj_r_squared": 0.45, "f_statistic": 5.0, "f_pvalue": 0.01, "pearson_r": 0.7},
          "multiple": {"formula": "y~x", "cluster": {"n_obs": 10, "r_squared": 0.6, "adj_r_squared": 0.5, "f_statistic": 6.0, "f_pvalue": 0.01}}}
    p2 = {"n_train": 8, "n_test": 2, "test_start": "2023-11-01", "selected_numeric": ["otp_lag1"], "selected_categorical": ["airline"],
          "ridge_alpha": 1.0, "lasso_alpha": 0.1, "best_rmse_model": "Ridge", "final_model": "Ridge",
          "selection_rule": "simplest within 5%", "final_beats_naive_baseline": True}
    import json
    (mdir / "phase1_results.json").write_text(json.dumps(p1))
    (mdir / "phase2_results.json").write_text(json.dumps(p2))
    pd.DataFrame({"R2": [0.6], "MAE": [2.0], "RMSE": [2.5]}, index=["Ridge"]).to_csv(tdir / "model_comparison.csv")
    out = report.build_report()
    assert out.exists() and (odir / "presentation.pptx").exists()
    assert "## 27. References" in out.read_text(encoding="utf-8")
