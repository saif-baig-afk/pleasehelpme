"""Regularised linear models and tree ensembles with chronological CV (brief sections 16-17)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from ..feature_selection.selectors import make_preprocessor
from ..utils.config import FIGURES, get_logger

log = get_logger(__name__)


def ridge_lasso_study(train: pd.DataFrame, y: str, numeric, categorical, n_splits=5, seed=42):
    """Alpha sweep, coefficient paths and CV-selected alphas. Standardised inputs -> comparable coefficients."""
    from ..feature_selection.selectors import transformed
    X, _ = transformed(train.sort_values("date"), numeric, categorical)
    yv = train.sort_values("date")[y].to_numpy(float)
    cv = TimeSeriesSplit(n_splits=n_splits)
    alphas = np.logspace(-3, 3, 40)

    ridge_cv = RidgeCV(alphas=alphas, cv=cv, scoring="neg_root_mean_squared_error").fit(X, yv)
    lasso_cv = LassoCV(alphas=np.logspace(-4, 1, 40), cv=cv, random_state=seed, max_iter=50000).fit(X, yv)
    ols = LinearRegression().fit(X, yv)

    ridge_path = pd.DataFrame([Ridge(alpha=a).fit(X, yv).coef_ for a in alphas], columns=X.columns, index=alphas)
    lasso_alphas = np.logspace(-4, 1, 40)
    lasso_path = pd.DataFrame([Lasso(alpha=a, max_iter=50000).fit(X, yv).coef_ for a in lasso_alphas], columns=X.columns, index=lasso_alphas)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, path, ttl, best in [(axes[0], ridge_path, "Ridge (L2) coefficient paths", ridge_cv.alpha_), (axes[1], lasso_path, "LASSO (L1) coefficient paths", lasso_cv.alpha_)]:
        for c in path.columns:
            ax.plot(path.index, path[c], lw=1)
        ax.set_xscale("log"); ax.axvline(best, color="k", ls="--", label=f"CV alpha = {best:.3g}")
        ax.set_title(ttl); ax.set_xlabel("alpha (log scale)"); ax.set_ylabel("Standardised coefficient"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "ridge_lasso_paths.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    from sklearn.model_selection import cross_val_score
    cv_rm = [-cross_val_score(Ridge(alpha=a), X, yv, cv=cv, scoring="neg_root_mean_squared_error").mean() for a in alphas]
    ax.plot(alphas, cv_rm, label="TimeSeriesSplit CV RMSE")
    ax.axvline(ridge_cv.alpha_, color="k", ls="--", label=f"Best alpha = {ridge_cv.alpha_:.3g}")
    ax.set_xscale("log"); ax.set_xlabel("Ridge alpha"); ax.set_ylabel("CV RMSE (OTP percentage points)")
    ax.set_title("Ridge: chronological CV RMSE vs regularization alpha"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "ridge_alpha_vs_rmse.png", dpi=200); plt.close(fig)

    coefs = pd.DataFrame({"OLS": ols.coef_, "Ridge": ridge_cv.coef_, "LASSO": lasso_cv.coef_}, index=X.columns)
    coefs["LASSO_eliminated"] = coefs["LASSO"].abs() < 1e-8
    return {"ridge_alpha": float(ridge_cv.alpha_), "lasso_alpha": float(lasso_cv.alpha_)}, coefs


def build_models(numeric, categorical, ridge_alpha, lasso_alpha, seed=42) -> dict:
    """Unfitted pipelines. Preprocessing lives inside the pipeline so CV folds never see test statistics."""
    def pipe(est, scale):
        return Pipeline([("pre", make_preprocessor(numeric, categorical, scale)), ("model", est)])
    return {
        "Multiple Linear Regression": pipe(LinearRegression(), True),
        "Ridge": pipe(Ridge(alpha=ridge_alpha), True),
        "LASSO": pipe(Lasso(alpha=lasso_alpha, max_iter=50000), True),
    }


def tuned_ensembles(numeric, categorical, n_splits=5, seed=42) -> dict:
    cv = TimeSeriesSplit(n_splits=n_splits)
    def gs(est, grid):
        return GridSearchCV(Pipeline([("pre", make_preprocessor(numeric, categorical, False)), ("model", est)]),
                            {f"model__{k}": v for k, v in grid.items()}, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    return {
        "Random Forest": gs(RandomForestRegressor(random_state=seed, n_jobs=-1),
                            {"n_estimators": [200, 400], "max_depth": [6, 12, None], "min_samples_leaf": [3, 10], "max_features": ["sqrt", 0.6]}),
        "Gradient Boosting": gs(GradientBoostingRegressor(random_state=seed),
                                {"n_estimators": [200, 400], "learning_rate": [0.03, 0.1], "max_depth": [2, 3, 4], "subsample": [0.8]}),
        "HistGradientBoosting": gs(HistGradientBoostingRegressor(random_state=seed),
                                   {"learning_rate": [0.03, 0.1], "max_depth": [3, None], "max_iter": [200, 400]}),
    }
