"""Chronological split helpers. Random splitting is never used for time-dependent data."""
from __future__ import annotations

import pandas as pd


def temporal_split(df: pd.DataFrame, time_col: str = "date", test_fraction: float = 0.2):
    """Split by calendar: the latest `test_fraction` of distinct months become the test set.

    Returns (train, test) with every train date strictly earlier than every test date.
    """
    dates = sorted(df[time_col].dropna().unique())
    if len(dates) < 5:
        raise ValueError("Need at least 5 distinct time periods for a temporal split.")
    cut = max(1, int(round(len(dates) * (1 - test_fraction))))
    cutoff = dates[cut]  # first test date
    train = df[df[time_col] < cutoff].copy()
    test = df[df[time_col] >= cutoff].copy()
    assert train[time_col].max() < test[time_col].min(), "temporal leakage in split"
    return train, test


def sort_for_time_cv(df: pd.DataFrame, time_col: str = "date") -> pd.DataFrame:
    """Sort rows by time so sklearn's TimeSeriesSplit respects chronology."""
    return df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
