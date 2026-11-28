"""SYNTHETIC DATA LIVES ONLY IN TESTS, to check code mechanics. It is never written to data/ or used in reports."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def panel():
    rng = np.random.default_rng(0)
    rows = []
    for ap in ["AAA", "BBB", "CCC", "DDD"]:
        for al in ["IndiGo", "Air India"]:
            base = rng.uniform(60, 85)
            for d in pd.date_range("2019-01-01", periods=48, freq="MS"):
                rows.append({"date": d, "airport_iata": ap, "airline": al, "otp_pct": float(np.clip(base + rng.normal(0, 5), 0, 100)),
                             "airport_traffic": rng.uniform(1e5, 5e5), "precip_mm": rng.uniform(0, 300)})
    df = pd.DataFrame(rows)
    df["region"] = df.airport_iata.map({"AAA": "North", "BBB": "South", "CCC": "East", "DDD": "West"})
    return df
