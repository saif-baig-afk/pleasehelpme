"""Simple and multiple OLS via statsmodels formulas, with cluster-robust inference as the extension."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from ..utils.config import get_logger

log = get_logger(__name__)


def _q(name: str) -> str:
    return f"Q('{name}')"


def fit_simple(df: pd.DataFrame, y: str, x: str):
    d = df[[y, x]].dropna()
    res = smf.ols(f"{_q(y)} ~ {_q(x)}", data=d).fit()
    return res, d


def fit_multiple(df: pd.DataFrame, y: str, numeric: list[str], categorical: list[str], cov_type: str = "nonrobust",
                 cluster_col: str | None = None):
    cols = [y] + numeric + categorical + ([cluster_col] if cluster_col else [])
    d = df[list(dict.fromkeys(cols))].dropna()
    rhs = [_q(c) for c in numeric] + [f"C({_q(c)})" for c in categorical]
    formula = f"{_q(y)} ~ " + " + ".join(rhs)
    model = smf.ols(formula, data=d)
    if cov_type == "cluster" and cluster_col:
        res = model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[cluster_col])[0]})
    elif cov_type != "nonrobust":
        res = model.fit(cov_type=cov_type)
    else:
        res = model.fit()
    return res, d, formula


def summary_frame(res, label: str = "") -> pd.DataFrame:
    ci = res.conf_int()
    t = pd.DataFrame({"coef": res.params, "std_err": res.bse, "t": res.tvalues, "p_value": res.pvalues,
                      "ci_low": ci[0], "ci_high": ci[1]})
    t["significant_5pct"] = t["p_value"] < 0.05
    t.insert(0, "model", label)
    return t


def fit_statistics(res) -> dict:
    return {"n_obs": int(res.nobs), "r_squared": float(res.rsquared), "adj_r_squared": float(res.rsquared_adj),
            "f_statistic": float(res.fvalue) if res.fvalue is not None else None,
            "f_pvalue": float(res.f_pvalue) if res.f_pvalue is not None else None,
            "aic": float(res.aic), "bic": float(res.bic), "cov_type": res.cov_type}


def interpret_coefficients(tbl: pd.DataFrame, y: str, top: int = 8) -> list[str]:
    """Plain-language lines generated from the fitted coefficients (association, not causation)."""
    lines = []
    t = tbl[~tbl.index.str.startswith("Intercept")].copy()
    t["abs_t"] = t["t"].abs()
    for name, r in t.sort_values("abs_t", ascending=False).head(top).iterrows():
        direction = "higher" if r["coef"] > 0 else "lower"
        sig = "statistically significant" if r["p_value"] < 0.05 else "not statistically significant"
        lines.append(f"{name}: a one-unit increase is associated with {abs(r['coef']):.3f} {direction} {y} "
                     f"(holding other variables fixed); {sig} (p={r['p_value']:.4f}). Association only - not proof of causation.")
    return lines
