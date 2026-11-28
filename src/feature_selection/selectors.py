"""Seven feature-selection techniques (brief section 15). Always fit on TRAIN data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE, SelectKBest, VarianceThreshold, f_regression, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..utils.config import get_logger

log = get_logger(__name__)


def make_preprocessor(numeric: list[str], categorical: list[str], scale: bool = True) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median", keep_empty_features=True))] + ([("sc", StandardScaler())] if scale else [])
    parts = [("num", Pipeline(num_steps), numeric)]
    if categorical:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), categorical))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def transformed(train: pd.DataFrame, numeric, categorical, scale=True):
    pre = make_preprocessor(numeric, categorical, scale)
    X = pre.fit_transform(train[numeric + categorical])
    return pd.DataFrame(X, columns=pre.get_feature_names_out(), index=train.index), pre


def run_all_selectors(train: pd.DataFrame, y: str, numeric: list[str], categorical: list[str], k: int = 10, seed: int = 42,
                      significance_pvalues: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (score table, selection matrix feature x method)."""
    X, _ = transformed(train, numeric, categorical)
    yv = train[y].to_numpy(float)
    k = min(k, X.shape[1])
    scores = pd.DataFrame(index=X.columns)

    scores["abs_correlation"] = [abs(np.corrcoef(X[c], yv)[0, 1]) if X[c].std() > 0 else 0 for c in X.columns]
    vt = VarianceThreshold(threshold=1e-3).fit(X)
    scores["variance_ok"] = vt.get_support()
    scores["f_regression"] = SelectKBest(f_regression, k="all").fit(X, yv).scores_
    scores["mutual_info"] = mutual_info_regression(X, yv, random_state=seed)
    rfe = RFE(LinearRegression(), n_features_to_select=k).fit(X, yv)
    scores["rfe_rank"] = rfe.ranking_
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=-1).fit(X, yv)
    scores["rf_importance"] = rf.feature_importances_
    if significance_pvalues is not None:
        def _match_pval(col: str) -> float:
            exact = [p for n, p in significance_pvalues.items() if f"Q('{col}')" in n or col == n]
            if exact:
                return float(exact[0])
            if "_" in col:
                pref, lvl = col.split("_", 1)
                hits = [p for n, p in significance_pvalues.items() if pref in n and f"[T.{lvl}]" in n]
                if hits:
                    return float(hits[0])
            hits = [p for n, p in significance_pvalues.items() if col in n]
            return float(min(hits)) if hits else np.nan
        scores["ols_p_value"] = [_match_pval(c) for c in X.columns]

    sel = pd.DataFrame(index=X.columns)
    sel["correlation"] = scores["abs_correlation"].rank(ascending=False) <= k
    sel["variance_threshold"] = scores["variance_ok"]
    sel["select_k_best_F"] = scores["f_regression"].rank(ascending=False) <= k
    sel["mutual_information"] = scores["mutual_info"].rank(ascending=False) <= k
    sel["rfe"] = scores["rfe_rank"] == 1
    sel["random_forest"] = scores["rf_importance"].rank(ascending=False) <= k
    if "ols_p_value" in scores:
        sel["ols_significance"] = scores["ols_p_value"] < 0.05
    sel["votes"] = sel.sum(axis=1)
    return scores, sel.sort_values("votes", ascending=False)


def consensus_features(sel: pd.DataFrame, min_votes: int = 4) -> list[str]:
    return list(sel.index[sel["votes"] >= min_votes])
