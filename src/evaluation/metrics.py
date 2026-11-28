"""Metrics and comparison tables (brief sections 18-19). Percent targets are clipped to the valid 0-100 range."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..utils.config import FIGURES


def clip_pct(pred) -> np.ndarray:
    return np.clip(np.asarray(pred, float), 0, 100)


def regression_metrics(y_true, y_pred, n_features: int | None = None) -> dict:
    y_true = np.asarray(y_true, float); y_pred = clip_pct(y_pred)
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    adj = 1 - (1 - r2) * (n - 1) / (n - n_features - 1) if n_features is not None and n - n_features - 1 > 0 else np.nan
    mse = mean_squared_error(y_true, y_pred)
    return {"R2": r2, "Adj_R2": adj, "MAE": mean_absolute_error(y_true, y_pred), "MSE": mse, "RMSE": float(np.sqrt(mse))}


def naive_baseline(test: pd.DataFrame, y: str, lag_col: str = "otp_lag1") -> dict:
    """'Next month = last month' benchmark: any useful model must beat this."""
    return regression_metrics(test[y], test[lag_col])


def diagnostic_plots(y_true, y_pred, name: str) -> None:
    y_true = np.asarray(y_true, float); y_pred = clip_pct(y_pred); err = y_true - y_pred
    safe = name.lower().replace(" ", "_")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].scatter(y_true, y_pred, s=8, alpha=0.4); lim = [min(y_true.min(), y_pred.min()), 100]
    axes[0].plot(lim, lim, "r--"); axes[0].set_title(f"Actual vs predicted - {name}")
    axes[0].set_xlabel("Actual OTP (%)"); axes[0].set_ylabel("Predicted OTP (%)")
    axes[1].scatter(y_pred, err, s=8, alpha=0.4); axes[1].axhline(0, color="r")
    axes[1].set_title(f"Residuals - {name}"); axes[1].set_xlabel("Predicted OTP (%)"); axes[1].set_ylabel("Actual - predicted (pp)")
    axes[2].hist(err, bins=40, edgecolor="white"); axes[2].set_title(f"Prediction error distribution - {name}")
    axes[2].set_xlabel("Error (percentage points)"); axes[2].set_ylabel("Frequency")
    fig.tight_layout(); fig.savefig(FIGURES / f"eval_{safe}.png", dpi=200); plt.close(fig)


def comparison_plot(tbl: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    tbl["RMSE"].sort_values().plot.barh(ax=ax)
    ax.set_title("Held-out RMSE by model (lower is better)"); ax.set_xlabel("RMSE (OTP percentage points)"); ax.set_ylabel("Model")
    fig.tight_layout(); fig.savefig(FIGURES / "model_comparison_rmse.png", dpi=200); plt.close(fig)
