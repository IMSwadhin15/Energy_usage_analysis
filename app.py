"""Step 4: a simple Streamlit dashboard with Plotly charts.

Run (after steps 1-3):  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"

st.set_page_config(page_title="Energy Usage Dashboard", layout="wide")
st.title("Energy Usage Analysis Dashboard")
st.caption("UCI Individual household electric power consumption, 2006-2010 (hourly averages)")


@st.cache_data  # read the files once, not on every click
def load():
    anomalies = pd.read_csv(DATA / "anomalies.csv", index_col="time", parse_dates=True)
    preds = pd.read_csv(DATA / "predictions.csv", index_col="time", parse_dates=True)
    metrics = json.loads((DATA / "metrics.json").read_text())
    return anomalies, preds, metrics


df, preds, metrics = load()

# Row of headline numbers
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Hours of data", f"{len(df):,}")
c2.metric("Average usage", f"{df['usage'].mean():.2f} kW")
c3.metric("Anomalies found", f"{df['is_anomaly'].sum():,}")
c4.metric("Model MAE", f"{metrics['mae']} kW")
c5.metric("Model R2", f"{metrics['r2']}")

# Chart 1: usage trend (daily and weekly averages so the line is readable)
st.subheader("Usage trend")
trend = pd.DataFrame({
    "daily average": df["usage"].resample("D").mean(),
    "weekly average": df["usage"].resample("W").mean(),
})
st.plotly_chart(px.line(trend, labels={"value": "kW", "time": "", "variable": ""}),
                width="stretch")

# Chart 2: anomalies shown as red dots on top of the hourly line
st.subheader("Anomalies (Isolation Forest)")
year = st.selectbox("Year", sorted(df.index.year.unique()), index=1)
part = df[df.index.year == year]
bad = part[part["is_anomaly"]]
fig = go.Figure()
fig.add_trace(go.Scatter(x=part.index, y=part["usage"], mode="lines",
                         name="hourly usage", line=dict(color="lightgrey", width=1)))
fig.add_trace(go.Scatter(x=bad.index, y=bad["usage"], mode="markers",
                         name=f"anomaly ({len(bad)})", marker=dict(color="red", size=5)))
fig.update_layout(yaxis_title="kW")
st.plotly_chart(fig, width="stretch")

# Chart 3: predicted vs real on the test period
st.subheader("Predicted vs real (test set)")
days = st.slider("Days to show", 3, 60, 14)
window = preds.iloc[: days * 24]
st.plotly_chart(px.line(window, labels={"value": "kW", "time": "", "variable": ""}),
                width="stretch")
st.write(f"Random Forest MAE **{metrics['mae']} kW**, R2 **{metrics['r2']}** on "
         f"{metrics['test_hours']:,} held-out hours. Baseline (same hour yesterday): "
         f"MAE {metrics['baseline_mae']} kW, R2 {metrics['baseline_r2']}.")
