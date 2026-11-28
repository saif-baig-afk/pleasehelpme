"""Estimator validation (brief section 13): time-aware CV coefficient stability and cluster bootstrap."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from patsy import dmatrices
from sklearn.model_selection import TimeSeriesSplit

from ..utils.config import FIGURES, get_logger
from ..utils.splits import sort_for_time_cv

log = get_logger(__name__)


def _design(df: pd.DataFrame, y: str, numeric: list[str], categorical: list[str]):
    rhs = [f"Q('{c}')" for c in numeric] + [f"C(Q('{c}'))" for c in categorical]
    yy, X = dmatrices(f"Q('{y}') ~ " + " + ".join(rhs), data=df, return_type="dataframe")
    return yy.iloc[:, 0], X


def _ols(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    keep = X.columns[(X != 0).any()]               # drop dummy columns absent from this sample
    beta, *_ = np.linalg.lstsq(X[keep].to_numpy(float), y.to_numpy(float), rcond=None)
    return pd.Series(beta, index=keep).reindex(X.columns)


def time_aware_cv_coefficients(df, y, numeric, categorical, time_col="date", n_splits=5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window folds (TimeSeriesSplit): fit OLS on the past, score on the next block.

    Returns (coefficients per fold, fold metrics). Random K-fold is deliberately not used: rows are time-dependent.
    """
    d = sort_for_time_cv(df[[y, time_col] + numeric + categorical].dropna(), time_col)
    yy, X = _design(d, y, numeric, categorical)
    coefs, metrics = [], []
    for k, (tr, te) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X), start=1):
        b = _ols(X.iloc[tr], yy.iloc[tr])
        pred = X.iloc[te].fillna(0).to_numpy(float) @ b.fillna(0).to_numpy(float)
        err = yy.iloc[te].to_numpy(float) - pred
        coefs.append(b.rename(f"fold_{k}"))
        ss_res, ss_tot = (err ** 2).sum(), ((yy.iloc[te] - yy.iloc[te].mean()) ** 2).sum()
        metrics.append({"fold": k, "n_train": len(tr), "n_test": len(te), "rmse": float(np.sqrt((err ** 2).mean())),
                        "mae": float(np.abs(err).mean()), "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan})
    return pd.concat(coefs, axis=1).T, pd.DataFrame(metrics)


def cluster_bootstrap(df, y, numeric, categorical, cluster_col="airport_iata", reps=1000, seed=42) -> pd.DataFrame:
    """Resample whole airports with replacement (respects within-airport dependence); refit OLS each time."""
    d = df[[y, cluster_col] + numeric + categorical].dropna().reset_index(drop=True)
    yy, X = _design(d, y, numeric, categorical)
    groups = d[cluster_col].to_numpy()
    idx_by_group = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    keys = np.array(list(idx_by_group))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        pick = rng.choice(keys, size=len(keys), replace=True)
        rows = np.concatenate([idx_by_group[g] for g in pick])
        out.append(_ols(X.iloc[rows], yy.iloc[rows]))
    return pd.DataFrame(out).reset_index(drop=True)


def summarise_coefficients(samples: pd.DataFrame) -> pd.DataFrame:
    s = samples.agg(["mean", "std"]).T
    s["ci_2.5%"] = samples.quantile(0.025); s["ci_97.5%"] = samples.quantile(0.975)
    s["cv_abs"] = (s["std"] / s["mean"].abs().replace(0, np.nan))
    s["share_valid"] = samples.notna().mean()
    s["sign_stable"] = (np.sign(s["ci_2.5%"]) == np.sign(s["ci_97.5%"]))
    return s


def plot_bootstrap(samples: pd.DataFrame, cols: list[str], tag: str) -> None:
    cols = [c for c in cols if c in samples.columns][:12]
    n = len(cols)
    if n == 0:
        return
    fig, axes = plt.subplots((n + 2) // 3, 3, figsize=(12, 3 * ((n + 2) // 3)), squeeze=False)
    for ax, c in zip(axes.ravel(), cols):
        ax.hist(samples[c].dropna(), bins=40, edgecolor="white"); ax.axvline(0, color="red", lw=1)
        ax.set_title(c[:40], fontsize=8); ax.set_xlabel("Bootstrap coefficient"); ax.set_ylabel("Frequency")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"Cluster-bootstrap coefficient distributions - {tag}")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(FIGURES / f"bootstrap_{tag}.png", dpi=200); plt.close(fig)
