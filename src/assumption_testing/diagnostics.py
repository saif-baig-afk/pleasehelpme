"""Regression assumption tests (brief section 12). Returns a summary table:
Assumption | Test | Result | Interpretation | Action Taken."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from ..utils.config import FIGURES, get_logger

log = get_logger(__name__)
ALPHA = 0.05


def _row(assumption, test, result, interp, action):
    return {"Assumption": assumption, "Test": test, "Result": result, "Interpretation": interp, "Action Taken": action}


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(FIGURES / f"{name}.png", dpi=200); plt.close(fig)


def run_diagnostics(res, data: pd.DataFrame, numeric_predictors: list[str], tag: str, time_order_cols=("airport_iata", "airline", "date")) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """`res` must be a plain (nonrobust) OLS results object. Returns (summary, influence_table, vif_table)."""
    resid, fitted = res.resid, res.fittedvalues
    rows = []

    # --- plots
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(fitted, resid, s=8, alpha=0.4); ax.axhline(0, color="red", lw=1)
    ax.set_title(f"Residuals vs fitted - {tag}"); ax.set_xlabel("Fitted OTP (%)"); ax.set_ylabel("Residual (percentage points)")
    _save(fig, f"resid_vs_fitted_{tag}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(resid, bins=40, edgecolor="white"); ax.set_title(f"Residual histogram - {tag}")
    ax.set_xlabel("Residual (percentage points)"); ax.set_ylabel("Frequency")
    _save(fig, f"resid_hist_{tag}")

    fig = sm.qqplot(resid, line="s"); fig.axes[0].set_title(f"Normal Q-Q plot of residuals - {tag}")
    _save(fig, f"qq_{tag}")

    # --- A. linearity: RESET
    try:
        rs = linear_reset(res, power=2, use_f=True)
        p = float(rs.pvalue)
        rows.append(_row("Linearity", "Ramsey RESET (powers of fitted values, order 2)", f"p = {p:.4g}",
                         "Functional form misspecified (nonlinearity/omitted terms)" if p < ALPHA else "No evidence of misspecification",
                         "Compare against nonlinear ML models in Phase 2" if p < ALPHA else "None"))
    except Exception as exc:  # noqa: BLE001
        rows.append(_row("Linearity", "Ramsey RESET", f"failed: {exc}", "n/a", "Inspect residual plot"))

    # --- B. normality
    jb, jbp, skew, kurt = jarque_bera(resid)
    rows.append(_row("Normality of residuals", "Jarque-Bera", f"JB={jb:.2f}, p={jbp:.4g}, skew={skew:.2f}, kurtosis={kurt:.2f}",
                     "Residuals deviate from normal" if jbp < ALPHA else "Consistent with normality",
                     "Large n: point estimates stay consistent; used robust SEs for inference" if jbp < ALPHA else "None"))
    if len(resid) <= 5000:
        sw, swp = stats.shapiro(resid)
        rows.append(_row("Normality of residuals", "Shapiro-Wilk", f"W={sw:.4f}, p={swp:.4g}",
                         "Reject normality" if swp < ALPHA else "Cannot reject normality", "Same as above" if swp < ALPHA else "None"))
    else:
        rows.append(_row("Normality of residuals", "Shapiro-Wilk", f"skipped (n={len(resid)} > 5000)", "Test over-sensitive at this n", "Used Q-Q plot + Jarque-Bera"))

    # --- C. homoscedasticity
    exog = res.model.exog
    lm, lmp, f, fp = het_breuschpagan(resid, exog)
    hetero = lmp < ALPHA
    rows.append(_row("Homoscedasticity", "Breusch-Pagan", f"LM={lm:.2f}, p={lmp:.4g}",
                     "Heteroscedasticity detected" if hetero else "No evidence of heteroscedasticity",
                     "Reported HC3 and cluster-robust SEs" if hetero else "None"))
    try:
        wl, wlp, _, _ = het_white(resid, exog)
        rows.append(_row("Homoscedasticity", "White", f"LM={wl:.2f}, p={wlp:.4g}",
                         "Heteroscedasticity detected" if wlp < ALPHA else "No evidence", "Robust SEs" if wlp < ALPHA else "None"))
    except Exception as exc:  # noqa: BLE001 - White needs n >> k^2
        rows.append(_row("Homoscedasticity", "White", f"not computed ({str(exc)[:60]})", "Too many regressors for White's test", "Used Breusch-Pagan"))

    # --- D. independence
    dw = durbin_watson(resid)
    rows.append(_row("Independence of errors", "Durbin-Watson (rows ordered by entity, time)", f"DW={dw:.3f}",
                     "Positive autocorrelation likely" if dw < 1.5 else ("Negative autocorrelation likely" if dw > 2.5 else "No strong first-order autocorrelation"),
                     "Cluster-robust SEs by airport; lagged OTP used in Phase 2" if (dw < 1.5 or dw > 2.5) else "Cluster-robust SEs reported anyway (panel structure)"))
    fig, ax = plt.subplots(figsize=(7, 4)); plot_acf(resid.values, lags=min(36, len(resid) // 4), ax=ax)
    ax.set_title(f"Residual autocorrelation (ACF) - {tag}"); ax.set_xlabel("Lag (rows within sorted panel)"); ax.set_ylabel("Autocorrelation")
    _save(fig, f"acf_{tag}")

    # --- E. multicollinearity (numeric predictors only; dummies are collinear by construction)
    vif = pd.DataFrame()
    num = [c for c in numeric_predictors if c in data.columns]
    if len(num) >= 2:
        X = sm.add_constant(data[num].dropna())
        vif = pd.DataFrame({"variable": X.columns,
                            "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]})
        vif["tolerance"] = 1 / vif["VIF"]
        vif = vif[vif["variable"] != "const"]
        worst = vif["VIF"].max()
        rows.append(_row("No multicollinearity", "VIF / tolerance (numeric predictors)", f"max VIF = {worst:.2f}",
                         "Severe (>10)" if worst > 10 else ("Moderate (5-10)" if worst > 5 else "Acceptable (<5)"),
                         "Consider dropping/combining predictors; Ridge in Phase 2" if worst > 5 else "None"))
        fig, ax = plt.subplots(figsize=(7, 6)); cm = data[num].corr()
        import seaborn as sns
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title(f"Predictor correlation matrix - {tag}"); _save(fig, f"corr_predictors_{tag}")

    # --- F. influence
    infl = res.get_influence()
    cooks = infl.cooks_distance[0]
    infl_tbl = pd.DataFrame({"std_resid": infl.resid_studentized_internal, "stud_resid": infl.resid_studentized_external,
                             "leverage": infl.hat_matrix_diag, "cooks_d": cooks}, index=res.model.data.row_labels)
    n, k = int(res.nobs), int(res.df_model + 1)
    n_cook = int((cooks > 4 / n).sum()); n_lev = int((infl_tbl["leverage"] > 2 * k / n).sum()); n_out = int((infl_tbl["stud_resid"].abs() > 3).sum())
    rows.append(_row("Outliers / influence", "Studentized residuals, leverage, Cook's D",
                     f"|stud.resid|>3: {n_out}; leverage>2k/n: {n_lev}; Cook's D>4/n: {n_cook}",
                     "Flagged points may be genuine disruptions (storms, airline collapses)",
                     "No observations deleted; flagged rows exported for review"))
    fig, ax = plt.subplots(figsize=(7, 4)); ax.stem(np.arange(len(cooks)), cooks, markerfmt=",")
    ax.axhline(4 / n, color="red", ls="--", label="4/n threshold"); ax.legend()
    ax.set_title(f"Cook's distance - {tag}"); ax.set_xlabel("Observation index"); ax.set_ylabel("Cook's distance")
    _save(fig, f"cooks_{tag}")

    # Component-plus-residual (partial residual) plots for numeric predictors (section 12.A)
    ccpr_cols = [c for c in numeric_predictors if f"Q('{c}')" in res.params.index][:6]
    if ccpr_cols:
        fig, axes = plt.subplots((len(ccpr_cols) + 2) // 3, min(3, len(ccpr_cols)), figsize=(12, 4 * ((len(ccpr_cols) + 2) // 3)), squeeze=False)
        for ax, c in zip(axes.ravel(), ccpr_cols):
            pname = f"Q('{c}')"
            pr = resid + res.params[pname] * data[c].loc[resid.index]
            ax.scatter(data[c].loc[resid.index], pr, s=6, alpha=0.35)
            xs = np.linspace(data[c].loc[resid.index].min(), data[c].loc[resid.index].max(), 50)
            ax.plot(xs, res.params[pname] * xs, color="red", lw=1.5)
            ax.set_title(f"CCPR: {c}", fontsize=9); ax.set_xlabel(c); ax.set_ylabel("Component + residual")
        for ax in axes.ravel()[len(ccpr_cols):]:
            ax.axis("off")
        fig.suptitle(f"Component-plus-residual plots - {tag}")
        _save(fig, f"ccpr_{tag}")

    return pd.DataFrame(rows), infl_tbl.sort_values("cooks_d", ascending=False).head(50), vif
