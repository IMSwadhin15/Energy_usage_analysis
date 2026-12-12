"""Step 3: predict hourly usage from time features with a Random Forest.

Run:  python src/model.py
Input:  data/hourly.csv
Output: data/predictions.csv (test period: real vs predicted) and data/metrics.json
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "data" / "hourly.csv"
PRED_PATH = ROOT / "data" / "predictions.csv"
METRICS_PATH = ROOT / "data" / "metrics.json"

FEATURES = ["hour", "weekday", "month", "is_weekend", "usage_24h_ago"]


def add_time_features(df):
    """Add simple columns the model can learn from."""
    out = df.copy()
    out["hour"] = out.index.hour
    out["weekday"] = out.index.dayofweek       # 0 = Monday
    out["month"] = out.index.month
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    # Usage at the same hour yesterday. shift(freq=) matches by timestamp,
    # so missing hours in the data don't shift values to the wrong place.
    out["usage_24h_ago"] = out["usage"].shift(24, freq="h").reindex(out.index)
    return out.dropna()


def split_data(df, test_size=0.2):
    """Split by time: first 80% for training, last 20% for testing.

    We do NOT shuffle, because in real life we predict the future from the past.
    """
    cut = int(len(df) * (1 - test_size))
    return df.iloc[:cut], df.iloc[cut:]


def main():
    df = add_time_features(pd.read_csv(IN_PATH, index_col="time", parse_dates=True))
    train, test = split_data(df)
    print(f"Train: {len(train):,} hours ({train.index.min().date()} to {train.index.max().date()})")
    print(f"Test:  {len(test):,} hours ({test.index.min().date()} to {test.index.max().date()})")

    # Train the model on the training part only
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1)
    model.fit(train[FEATURES], train["usage"])
    pred = model.predict(test[FEATURES])

    # Score on the held-out test part
    mae = mean_absolute_error(test["usage"], pred)
    r2 = r2_score(test["usage"], pred)
    # Baseline: just guess "same as yesterday at this hour". A model should beat this.
    base_mae = mean_absolute_error(test["usage"], test["usage_24h_ago"])
    base_r2 = r2_score(test["usage"], test["usage_24h_ago"])

    print(f"Random Forest  -> MAE: {mae:.3f} kW, R2: {r2:.3f}")
    print(f"Baseline (24h) -> MAE: {base_mae:.3f} kW, R2: {base_r2:.3f}")

    # Which features mattered most?
    for name, imp in sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1]):
        print(f"  {name:15s} {imp:.2f}")

    # Save results for the dashboard
    pd.DataFrame({"real": test["usage"], "predicted": pred}, index=test.index).to_csv(PRED_PATH)
    metrics = {"mae": round(mae, 3), "r2": round(r2, 3),
               "baseline_mae": round(base_mae, 3), "baseline_r2": round(base_r2, 3),
               "train_hours": len(train), "test_hours": len(test)}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved {PRED_PATH} and {METRICS_PATH}")


if __name__ == "__main__":
    main()
