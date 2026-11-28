"""Phase 2: feature selection, Ridge/LASSO, ML models, chronological comparison and final model choice."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline

from ..evaluation.metrics import clip_pct, comparison_plot, diagnostic_plots, naive_baseline, regression_metrics
from ..feature_engineering.build import predictive_frame
from ..feature_selection.selectors import make_preprocessor, run_all_selectors, consensus_features
from ..machine_learning.models import build_models, ridge_lasso_study, tuned_ensembles
from ..statistical_models.ols import fit_multiple
from ..utils.config import MODELS, PREDICTIONS, PROCESSED, ROOT, get_logger, load_config
from ..utils.io import load_frame, save_json, save_table
from ..utils.splits import sort_for_time_cv, temporal_split

log = get_logger(__name__)
COMPLEXITY = {"Simple Linear Regression": 1, "Multiple Linear Regression": 2, "Ridge": 3, "LASSO": 3,
              "Random Forest": 5, "Gradient Boosting": 5, "HistGradientBoosting": 5}


def original_columns(selected: list[str], numeric: list[str], categorical: list[str]) -> tuple[list[str], list[str]]:
    n = [c for c in numeric if c in selected]
    c = [c for c in categorical if any(s.startswith(c + "_") for s in selected)]
    return n, c


def run_phase2() -> dict:
    cfg = load_config(); y = cfg["targets"]["primary"]; p2 = cfg["phase2"]; seed = cfg["seed"]
    df = load_frame(PROCESSED / "airport_airline_month"); df["date"] = pd.to_datetime(df["date"])
    frame, num_all, cat_all = predictive_frame(df, cfg, y)
    train, test = temporal_split(frame, "date", p2["test_fraction"])
    train = sort_for_time_cv(train)
    log.info("train %d rows (to %s) | test %d rows (from %s)", len(train), train.date.max().date(), len(test), test.date.min().date())
    out = {"n_train": len(train), "n_test": len(test), "train_end": str(train.date.max().date()), "test_start": str(test.date.min().date()),
           "numeric_candidates": num_all, "categorical_candidates": cat_all}

    # ---- feature selection (train only, all 7 methods including OLS significance)
    try:
        res_tr, _, _ = fit_multiple(train, y, num_all, cat_all)
        tr_pvals = res_tr.pvalues
    except Exception as exc:  # noqa: BLE001
        log.warning("OLS p-value calculation on train failed (%s); running 6 selectors", exc)
        tr_pvals = None
    scores, sel = run_all_selectors(train, y, num_all, cat_all, k=p2["top_k_features"], seed=seed, significance_pvalues=tr_pvals)
    save_table(scores, "feature_scores"); save_table(sel, "feature_selection_matrix")
    chosen = consensus_features(sel, min_votes=4)
    num_f, cat_f = original_columns(chosen, num_all, cat_all)
    if len(num_f) + len(cat_f) < 3:
        log.warning("fewer than 3 consensus features; falling back to all candidates"); num_f, cat_f = num_all, cat_all
    out["selected_numeric"], out["selected_categorical"] = num_f, cat_f

    # ---- regularisation on selected features
    alphas, coefs = ridge_lasso_study(train, y, num_f, cat_f, p2["n_splits"], seed)
    save_table(coefs, "ols_ridge_lasso_coefficients"); out.update(alphas)

    # ---- fit all models
    cv = TimeSeriesSplit(n_splits=p2["n_splits"])
    fitted: dict = {}
    models = build_models(num_f, cat_f, alphas["ridge_alpha"], alphas["lasso_alpha"], seed)
    for name, m in models.items():
        m.fit(train[num_f + cat_f], train[y]); fitted[name] = m
    for name, gs in tuned_ensembles(num_f, cat_f, p2["n_splits"], seed).items():
        gs.fit(train[num_f + cat_f], train[y]); fitted[name] = gs.best_estimator_; out[f"{name}_best_params"] = gs.best_params_

    # simple regression: single predictor chosen by TRAIN correlation only
    sp = train[num_f].corrwith(train[y]).abs().idxmax()
    simple = Pipeline([("pre", make_preprocessor([sp], [], True)), ("model", LinearRegression())]).fit(train[[sp]], train[y])
    fitted["Simple Linear Regression"] = simple; out["simple_predictor"] = sp

    rows, preds = [], test[["date", "airport_iata", "airline", y]].copy()
    for name, m in fitted.items():
        cols = [sp] if name == "Simple Linear Regression" else num_f + cat_f
        p = clip_pct(m.predict(test[cols])); preds[name] = p
        n_feat = 1 if name == "Simple Linear Regression" else (m.named_steps["pre"].transform(test[cols].head(2)).shape[1] if COMPLEXITY[name] <= 3 else None)
        met = regression_metrics(test[y], p, n_feat)
        cvs = -cross_val_score(m, train[cols], train[y], cv=cv, scoring="neg_root_mean_squared_error")
        met.update({"CV_RMSE_mean": cvs.mean(), "CV_RMSE_std": cvs.std(), "complexity_rank": COMPLEXITY[name]})
        rows.append(pd.Series(met, name=name)); diagnostic_plots(test[y], p, name)
    comp = pd.DataFrame(rows)
    comp.loc["Naive (last month's OTP)"] = pd.Series({**naive_baseline(test, y), "CV_RMSE_mean": np.nan, "CV_RMSE_std": np.nan, "complexity_rank": 0})
    comp["gen_gap_RMSE"] = comp["RMSE"] - comp["CV_RMSE_mean"]
    save_table(comp, "model_comparison"); comparison_plot(comp); preds.to_csv(PREDICTIONS / "test_predictions.csv", index=False)

    # ---- final selection rule (stated, not just "highest R2"): within 5% of best test RMSE, pick the simplest model
    cand = comp.drop(index="Naive (last month's OTP)")
    best_rmse = cand["RMSE"].min(); ok = cand[cand["RMSE"] <= best_rmse * 1.05]
    final = ok.sort_values(["complexity_rank", "RMSE"]).index[0]
    beats_naive = bool(cand.loc[final, "RMSE"] < comp.loc["Naive (last month's OTP)", "RMSE"])
    out.update({"final_model": final, "selection_rule": "simplest model with test RMSE within 5% of the best model",
                "best_rmse_model": cand["RMSE"].idxmin(), "final_beats_naive_baseline": beats_naive})
    fcols = [sp] if final == "Simple Linear Regression" else num_f + cat_f
    pi = permutation_importance(fitted[final], test[fcols], test[y], n_repeats=20, random_state=seed, scoring="neg_root_mean_squared_error")
    save_table(pd.DataFrame({"importance": pi.importances_mean, "std": pi.importances_std}, index=fcols).sort_values("importance", ascending=False), "final_model_permutation_importance")
    joblib.dump(fitted[final], MODELS / "final_model.joblib")
    save_json(out, "phase2_results"); save_json(comp.to_dict(orient="index"), "model_metrics")
    p2_dir = ROOT / "reports" / "phase2"
    p2_dir.mkdir(parents=True, exist_ok=True)
    (p2_dir / "phase2_summary.md").write_text(
        f"# Phase 2 Summary\n- Train rows: {len(train):,} (to {out['train_end']}) | Test rows: {len(test):,} (from {out['test_start']})\n"
        f"- Best RMSE model: {out['best_rmse_model']} | Selected final model: {final}\n"
        f"- Selection rule: {out['selection_rule']} | Beats naive baseline: {beats_naive}\n",
        encoding="utf-8",
    )
    return out
