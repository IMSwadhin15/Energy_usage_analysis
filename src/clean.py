"""Step 1: clean the raw data, turn it into hourly averages, and plot patterns.

Run:  python src/clean.py
Input:  data/household_power_consumption.txt  (1 row per minute)
Output: data/hourly.csv and a few PNGs in plots/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files, no pop-up windows
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "household_power_consumption.txt"
OUT_PATH = ROOT / "data" / "hourly.csv"
PLOTS = ROOT / "plots"


def load_raw(path=RAW_PATH):
    """Read the raw file. Everything is read as text first; clean_data fixes types."""
    # The file uses ';' between columns and '?' for missing readings
    return pd.read_csv(path, sep=";", dtype=str, usecols=["Date", "Time", "Global_active_power"])


def clean_data(raw):
    """Turn raw minute rows into a clean series indexed by time.

    Returns a DataFrame with one column 'usage' (kilowatts), one row per minute.
    """
    df = pd.DataFrame()
    # 1. Join Date + Time into a real datetime (dates are day/month/year)
    df["time"] = pd.to_datetime(raw["Date"] + " " + raw["Time"],
                                format="%d/%m/%Y %H:%M:%S", errors="coerce")
    # 2. Convert usage to a number; '?' and other junk become NaN (missing)
    df["usage"] = pd.to_numeric(raw["Global_active_power"], errors="coerce")

    # 3. Remove bad rows: unreadable time, duplicate times, or negative power
    df = df.dropna(subset=["time"])
    df = df.drop_duplicates(subset="time")
    df = df[~(df["usage"] < 0)]  # keeps NaN rows for now, drops negatives

    # 4. Sort by time and use time as the index
    df = df.sort_values("time").set_index("time")

    # 5. Fill short gaps (up to 60 minutes) by drawing a straight line between
    #    the known values. Longer gaps stay missing, because guessing is risky.
    df["usage"] = df["usage"].interpolate(method="time", limit=60)
    return df


def to_hourly(df):
    """Average the minute readings into one value per hour and drop empty hours."""
    return df.resample("h").mean().dropna()


def make_plots(hourly):
    """Save 4 simple plots that show the daily and weekly patterns."""
    PLOTS.mkdir(exist_ok=True)
    usage = hourly["usage"]

    # Plot 1: daily average over the whole 4 years
    usage.resample("D").mean().plot(figsize=(12, 4), title="Daily average power (kW)")
    plt.ylabel("kW")
    plt.tight_layout(); plt.savefig(PLOTS / "daily_trend.png"); plt.close()

    # Plot 2: average for each hour of the day (0-23)
    usage.groupby(usage.index.hour).mean().plot(kind="bar", figsize=(10, 4),
                                                title="Average power by hour of day")
    plt.xlabel("Hour"); plt.ylabel("kW")
    plt.tight_layout(); plt.savefig(PLOTS / "by_hour.png"); plt.close()

    # Plot 3: average for each day of the week
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    by_day = usage.groupby(usage.index.dayofweek).mean()
    by_day.index = days
    by_day.plot(kind="bar", figsize=(8, 4), title="Average power by day of week")
    plt.ylabel("kW")
    plt.tight_layout(); plt.savefig(PLOTS / "by_weekday.png"); plt.close()

    # Plot 4: heatmap of hour x weekday, so both patterns show at once
    table = usage.groupby([usage.index.dayofweek, usage.index.hour]).mean().unstack()
    plt.figure(figsize=(12, 4))
    plt.imshow(table, aspect="auto", cmap="viridis")
    plt.colorbar(label="kW")
    plt.yticks(range(7), days); plt.xlabel("Hour of day")
    plt.title("Average power: weekday x hour")
    plt.tight_layout(); plt.savefig(PLOTS / "heatmap.png"); plt.close()


def main():
    raw = load_raw()
    print(f"Raw rows: {len(raw):,}")
    print(f"Missing usage values ('?'): {(raw['Global_active_power'] == '?').sum():,}")

    minutes = clean_data(raw)
    print(f"Still missing after filling short gaps: {minutes['usage'].isna().sum():,} minutes")

    hourly = to_hourly(minutes)
    print(f"Hourly rows: {len(hourly):,}  ({hourly.index.min()} to {hourly.index.max()})")
    print(f"Average usage: {hourly['usage'].mean():.3f} kW")

    # Simple pattern facts printed for the README
    by_hour = hourly["usage"].groupby(hourly.index.hour).mean()
    print(f"Busiest hour: {by_hour.idxmax()}:00 ({by_hour.max():.2f} kW), "
          f"quietest hour: {by_hour.idxmin()}:00 ({by_hour.min():.2f} kW)")
    weekend = hourly.index.dayofweek >= 5
    print(f"Weekday avg: {hourly['usage'][~weekend].mean():.3f} kW, "
          f"weekend avg: {hourly['usage'][weekend].mean():.3f} kW")

    hourly.to_csv(OUT_PATH)
    make_plots(hourly)
    print(f"Saved {OUT_PATH} and plots in {PLOTS}")


if __name__ == "__main__":
    main()
