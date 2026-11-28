"""Small I/O helpers: parquet with CSV fallback, saving tables with provenance."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import TABLES, METRICS, get_logger

log = get_logger(__name__)


def save_frame(df: pd.DataFrame, path: Path) -> Path:
    """Save as compressed parquet; fall back to CSV if pyarrow is unavailable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path.with_suffix(".parquet"), compression="snappy", index=False)
        return path.with_suffix(".parquet")
    except ImportError:
        log.warning("pyarrow missing; writing CSV instead of parquet for %s", path.name)
        df.to_csv(path.with_suffix(".csv"), index=False)
        return path.with_suffix(".csv")


def load_frame(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.with_suffix(".parquet").exists():
        return pd.read_parquet(path.with_suffix(".parquet"))
    if path.with_suffix(".csv").exists():
        return pd.read_csv(path.with_suffix(".csv"), parse_dates=[c for c in ("date",) if c in pd.read_csv(path.with_suffix(".csv"), nrows=0).columns])
    raise FileNotFoundError(f"{path} (.parquet/.csv) not found - run the earlier pipeline steps first.")


def save_table(df: pd.DataFrame, name: str, index: bool = True) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / f"{name}.csv"
    df.to_csv(out, index=index)
    return out


def save_json(obj: dict, name: str) -> Path:
    METRICS.mkdir(parents=True, exist_ok=True)
    out = METRICS / f"{name}.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)
    return out


def load_json(name: str) -> dict:
    with open(METRICS / f"{name}.json", "r", encoding="utf-8") as fh:
        return json.load(fh)
