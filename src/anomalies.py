"""Step 2: find unusual hours with an Isolation Forest.

Run:  python src/anomalies.py
Input:  data/hourly.csv
Output: data/anomalies.csv (all hours + an 'is_anomaly' column) and plots/anomalies.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "data" / "hourly.csv"
OUT_PATH = ROOT / "data" / "anomalies.csv"
PLOT_PATH = ROOT / "plots" / "anomalies.png"


def find_anomalies(df, contamination=0.01):
    """Add an 'is_anomaly' column (True/False) to a DataFrame with a time index and 'usage'.

    We give the model the usage AND the hour/weekday, so "3 kW at 4 a.m." can look
    strange even though "3 kW at 8 p.m." is normal.
    contamination=0.01 means "expect about 1% of hours to be unusual".
    """
    features = pd.DataFrame({
        "usage": df["usage"],
        "hour": df.index.hour,
        "weekday": df.index.dayofweek,
    })
    model = IsolationForest(contamination=contamination, random_state=42)
    labels = model.fit_predict(features)  # -1 = anomaly, 1 = normal
    out = df.copy()
    out["is_anomaly"] = labels == -1
    return out


def main():
    df = pd.read_csv(IN_PATH, index_col="time", parse_dates=True)
    result = find_anomalies(df)

    anomalies = result[result["is_anomaly"]]
    print(f"Hours checked: {len(result):,}")
    print(f"Anomalies found: {len(anomalies):,} ({len(anomalies) / len(result):.1%})")
    print(f"Average usage in anomaly hours: {anomalies['usage'].mean():.2f} kW "
          f"(normal hours: {result.loc[~result['is_anomaly'], 'usage'].mean():.2f} kW)")

    # Plot: grey line for all hours, red dots for anomalies
    plt.figure(figsize=(12, 4))
    plt.plot(result.index, result["usage"], color="lightgrey", linewidth=0.5, label="hourly usage")
    plt.scatter(anomalies.index, anomalies["usage"], color="red", s=6, label="anomaly")
    plt.title(f"Isolation Forest anomalies ({len(anomalies)} hours)")
    plt.ylabel("kW"); plt.legend()
    plt.tight_layout(); plt.savefig(PLOT_PATH); plt.close()

    result.to_csv(OUT_PATH)
    print(f"Saved {OUT_PATH} and {PLOT_PATH}")


if __name__ == "__main__":
    main()
