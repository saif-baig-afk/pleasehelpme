"""Data-quality audit for every dataset (brief section 4). Nothing is dropped or imputed here."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ..utils.config import FIGURES, get_logger
from ..utils.io import save_table

log = get_logger(__name__)


def audit_frame(df: pd.DataFrame, name: str, *, source: str, license_: str, observation_level: str,
                date_col: str | None = None, airline_col: str | None = None, airport_col: str | None = None,
                state_col: str | None = None, file_path: Path | None = None, leakage_note: str = "",
                decision: str = "", decision_reason: str = "") -> dict:
    """Return one audit record and save per-column tables to reports/tables/."""
    n = len(df)
    col = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "n_unique": df.nunique(dropna=True),
        "n_missing": df.isna().sum(),
        "pct_missing": (df.isna().mean() * 100).round(2),
    })
    save_table(col, f"audit_columns_{name}")
    rec = {
        "dataset": name, "rows": n, "columns": df.shape[1],
        "file_size_mb": round(Path(file_path).stat().st_size / 1e6, 3) if file_path and Path(file_path).exists() else None,
        "column_names": list(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "date_min": str(df[date_col].min()) if date_col and date_col in df else None,
        "date_max": str(df[date_col].max()) if date_col and date_col in df else None,
        "n_airlines": int(df[airline_col].nunique()) if airline_col and airline_col in df else None,
        "n_airports": int(df[airport_col].nunique()) if airport_col and airport_col in df else None,
        "n_states": int(df[state_col].nunique()) if state_col and state_col in df else None,
        "source": source, "license": license_, "observation_level": observation_level,
        "potential_leakage": leakage_note, "decision": decision, "decision_reason": decision_reason,
    }
    num = df.select_dtypes("number")
    if not num.empty:
        save_table(num.describe().T, f"audit_numeric_summary_{name}")
    cat = df.select_dtypes(exclude="number")
    if not cat.empty:
        save_table(cat.describe().T, f"audit_categorical_summary_{name}")
    _missing_plots(df, name)
    return rec


def _missing_plots(df: pd.DataFrame, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    if df.empty:
        return
    sample = df.sample(min(len(df), 500), random_state=0) if len(df) > 500 else df
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(sample.isna(), cbar=False, ax=ax, yticklabels=False)
    ax.set_title(f"Missing values - {name} (yellow/dark = missing; sample of {len(sample)} rows)")
    ax.set_xlabel("Column"); ax.set_ylabel("Row (sampled)")
    fig.tight_layout(); fig.savefig(FIGURES / f"missing_heatmap_{name}.png", dpi=200); plt.close(fig)

    pct = (df.isna().mean() * 100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.3 * len(pct))))
    pct.plot.barh(ax=ax)
    ax.set_title(f"Missing-value percentage by column - {name}")
    ax.set_xlabel("Missing values (%)"); ax.set_ylabel("Column")
    fig.tight_layout(); fig.savefig(FIGURES / f"missing_pct_{name}.png", dpi=200); plt.close(fig)


def decide(pct_missing_target: float, rows: int, has_provenance: bool, is_target_level_data: bool) -> tuple[str, str]:
    """Transparent, rule-based decision used in the audit table."""
    if not has_provenance:
        return "Rejected", "No verifiable provenance."
    if rows == 0:
        return "Rejected", "Dataset is empty."
    if not is_target_level_data:
        return "Accepted with limitations", "Valid source but cannot supply the target (e.g. schedules or weather); used as predictors only."
    if pct_missing_target > 20:
        return "Accepted with limitations", f"{pct_missing_target:.1f}% of target values missing."
    return "Accepted", "Verified provenance, adequate target coverage."
