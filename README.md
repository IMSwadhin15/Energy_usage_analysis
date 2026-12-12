# Energy Usage Analysis Dashboard

A small end-to-end data analysis project on real household electricity data:
cleaning with Pandas, anomaly detection with Isolation Forest, a Random Forest
prediction model, and a Streamlit + Plotly dashboard.

**Dataset:** [UCI Individual household electric power consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).
It covers one house near Paris, measured once per minute from Dec 2006 to Nov 2010, about 2 million rows.
We use the `Global_active_power` column (kilowatts).

## Setup

```bash
pip install -r requirements.txt
```

## Run each step (in order)

```bash
python src/download_data.py
```
```bash
python src/clean.py
```
```bash
python src/anomalies.py
```
```bash
python src/model.py
```
```bash
streamlit run app.py
```
```bash
pytest -q
```

| Step | File | What it does | Output |
|---|---|---|---|
| 0 | `src/download_data.py` | Downloads and unzips the dataset (about 20 MB) | `data/household_power_consumption.txt` |
| 1 | `src/clean.py` | Fixes missing/bad rows, averages each hour, plots patterns | `data/hourly.csv`, `plots/*.png` |
| 2 | `src/anomalies.py` | Isolation Forest finds unusual hours | `data/anomalies.csv`, `plots/anomalies.png` |
| 3 | `src/model.py` | Random Forest predicts hourly usage, scored on a held-out test set | `data/predictions.csv`, `data/metrics.json` |
| 4 | `app.py` | Dashboard: trend, anomalies, predicted vs real | opens http://localhost:8501 |

The `data/` folder is in `.gitignore`. Run the download script to recreate it.

## Results (from the actual runs)

**Cleaning**
- Raw rows: 2,075,259 (one per minute), of which 25,979 had a missing value (`?`)
- Gaps of up to 60 minutes were filled by interpolation. 25,151 minutes were in longer gaps and were left out.
- Result: **34,176 hourly rows**, average usage **1.092 kW**

**Patterns**
- Busiest hour: **20:00 (1.90 kW)**. Quietest hour: **04:00 (0.44 kW)**.
- There is a morning peak around 7–8 a.m. and a larger evening peak from 7 to 10 p.m.
- Weekends use more than weekdays: **1.234 kW vs 1.036 kW** (about 19% more).
- Usage is higher in winter and lower in summer: December averages 1.49 kW and August 0.57 kW.

![heatmap](plots/heatmap.png)

**Anomalies (Isolation Forest, contamination = 1%)**
- **342 anomalous hours** were found out of 34,176
- Average usage in those hours was 4.17 kW, compared with 1.06 kW in normal hours

![anomalies](plots/anomalies.png)

**Prediction (Random Forest, time-ordered 80/20 split)**
- Features: hour, weekday, month, weekend flag, usage at the same hour yesterday
- Train: 27,196 hours (Dec 2006 – Feb 2010). Test: 6,799 hours (Feb 2010 – Nov 2010).

| Model | MAE (kW) | R² |
|---|---|---|
| Baseline: "same hour yesterday" | 0.535 | -0.118 |
| **Random Forest** | **0.451** | **0.298** |

The model is about 16% more accurate (MAE) than the simple baseline. An R² of 0.3 is modest.
One household's hourly usage depends a lot on when people switch appliances on, and the time features can't see that.

## Tests

`tests/test_pipeline.py` has 3 tests: the cleaning function, anomaly detection on a tiny
made-up series with one spike, and the time-ordered train/test split. All 3 pass.

See **LEARN.md** for a plain-language walkthrough and interview prep.
