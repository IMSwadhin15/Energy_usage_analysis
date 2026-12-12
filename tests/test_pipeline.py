"""Three small tests. Run:  pytest -q

They use tiny made-up tables, so they run in a second and don't need the real data.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Let the tests import the files in src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anomalies import find_anomalies
from clean import clean_data
from model import split_data


def test_clean_data_fixes_bad_rows():
    # 6 raw rows: one '?' (missing), one duplicate time, one negative value, one bad date
    raw = pd.DataFrame({
        "Date": ["1/1/2007"] * 5 + ["not a date"],
        "Time": ["00:00:00", "00:01:00", "00:02:00", "00:02:00", "00:03:00", "00:04:00"],
        "Global_active_power": ["1.0", "?", "3.0", "9.0", "-2.0", "1.0"],
    })
    df = clean_data(raw)
    # Bad date, duplicate (9.0) and negative rows are removed -> 3 rows left
    assert len(df) == 3
    # The '?' at 00:01 sits between 1.0 and 3.0, so it is filled with 2.0
    assert df["usage"].tolist() == [1.0, 2.0, 3.0]


def test_find_anomalies_flags_the_spike():
    # 200 hours of steady usage around 1 kW, plus one huge spike of 50 kW
    times = pd.date_range("2007-01-01", periods=200, freq="h")
    usage = np.full(200, 1.0)
    usage[100] = 50.0
    df = pd.DataFrame({"usage": usage}, index=times)

    result = find_anomalies(df, contamination=0.01)
    # The spike must be flagged
    assert result["is_anomaly"].iloc[100]
    # And only a few rows (about 1%) are flagged in total
    assert result["is_anomaly"].sum() <= 3


def test_split_keeps_time_order():
    times = pd.date_range("2007-01-01", periods=100, freq="h")
    df = pd.DataFrame({"usage": range(100)}, index=times)

    train, test = split_data(df, test_size=0.2)
    assert len(train) == 80 and len(test) == 20
    # Every test hour comes after every training hour (no peeking into the future)
    assert train.index.max() < test.index.min()
