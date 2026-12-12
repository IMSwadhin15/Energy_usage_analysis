# LEARN: how this project works, in plain language

Read the files in this order. Each one does one job and passes a CSV file to the next.

## 1. `src/download_data.py`: get the data
It downloads a zip file from the UCI website and unzips it into `data/`.
Inside is one text file with a row for every minute over 4 years, about 2 million rows.
Each row has a date, a time and the power the house was using in kilowatts.

## 2. `src/clean.py`: clean it and look at patterns
Real data is messy. Here is what we fix:
- **Missing values**: about 26,000 readings are `?`. `pd.to_numeric(..., errors="coerce")` turns them into `NaN` (empty).
- **Bad rows**: rows with an unreadable date, duplicate times or negative power are dropped.
- **Filling gaps**: if a gap is short (60 minutes or less), we draw a straight line between the readings on either side (`interpolate`).
  Longer gaps, such as the days when the meter was off, stay empty, because a guess over several days would be made-up data.
- **Hourly averages**: 2 million minutes is too much detail, so `resample("h").mean()` turns them into about 34,000 hourly values.

Then we group by hour of day and by day of week and plot the averages. The heatmap shows both at once.
Mornings and evenings are busy, nights are quiet, and weekends are busier during the day because people are at home.

## 3. `src/anomalies.py`: find unusual hours
An **Isolation Forest** builds many random "trees" that keep splitting the data at random points.
A normal point sits in a crowd and needs many splits to be isolated.
A weird point, such as 6 kW at 4 a.m., gets isolated after only a few splits. Fewer splits means more unusual.
We tell it to expect about 1% anomalies (`contamination=0.01`), and it finds 342 hours.
We give it the hour and the weekday as well as the usage, so the same value can be normal in the evening and strange at night.

## 4. `src/model.py`: predict usage
- **Features** (inputs): hour, weekday, month, weekend yes/no, and usage at the same hour yesterday.
- **Target** (what we predict): usage this hour.
- **Split by time**: the first 80% of hours train the model and the last 20% test it.
  We never shuffle, because that would let the model "see the future".
- **Random Forest**: it averages 100 decision trees, and each tree learns rules like "if hour is 20 and month is January, then usage is high".
- **Scores**: MAE is the average error in kW (lower is better). R² is how much of the ups and downs we explain: 1 is perfect, 0 is no better than guessing the average.
- **Baseline**: we compare against a simple guess ("same as yesterday"). A model only counts as useful if it beats the baseline.

Result: MAE 0.451 kW and R² 0.298, against a baseline MAE of 0.535. The model beats the baseline, but it is far from perfect, and that is normal for a single house.

## 5. `app.py`: the dashboard
Streamlit turns a Python script into a web page. Every `st.something(...)` call adds an element to the page.
Plotly makes the charts interactive, so you can zoom and hover.
`@st.cache_data` means the CSVs are read once instead of on every click.

## 6. `tests/test_pipeline.py`: tests
Each test builds a tiny table by hand where we know the right answer, runs our function on it and checks the result with `assert`.
For example, a flat line with one 50 kW spike: the anomaly function must flag the spike.

---

## 8 interview questions (with short spoken-style answers)

**1. Walk me through this project.**
"I took about 2 million minute-level readings of real household power data from UCI. I cleaned them, turned them into hourly averages and looked at daily and weekly patterns. I used an Isolation Forest to flag unusual hours, trained a Random Forest to predict hourly usage, and put it all in a Streamlit dashboard with Plotly charts. I also added pytest tests for the main functions."

**2. How did you handle missing data?**
"The missing readings were marked with a question mark, so I converted them to NaN. For short gaps of up to an hour I used time-based interpolation, because power doesn't usually jump much in a few minutes. Longer gaps I left out, because filling several days would just be inventing data."

**3. What patterns did you find?**
"There's a small morning peak around 7 a.m. and a bigger evening peak around 8 p.m., when it reaches about 1.9 kW. 4 a.m. is the quietest hour at about 0.44 kW. Weekends use about 19% more than weekdays, and winter is much higher than summer, which is probably heating and lighting."

**4. How does Isolation Forest work, and why did you pick it?**
"It randomly splits the data again and again. Unusual points get separated in very few splits because they're far from the crowd. I picked it because it doesn't need labelled anomalies and it handles more than one feature, so I could include the hour of day. 3 kW at 8 p.m. is normal, but at 4 a.m. it's odd."

**5. How do you know the anomalies are real?**
"Honestly, without labels I can't be sure. The contamination setting decides roughly how many get flagged. What I checked is that the flagged hours average about 4.2 kW against 1.1 kW for normal hours, and they look like real spikes on the plot. In a real job I'd confirm a sample with someone who knows the house or the system."

**6. Why didn't you shuffle the data before splitting?**
"It's a time series. If I shuffled, the model would train on hours from after the test period, and that's leaking the future. So I trained on the first 80% of time and tested on the last 20%, which is how it would actually be used."

**7. Your R² is only 0.3. Is that bad?**
"It's modest, but it's honest. One household's hourly usage depends a lot on when someone turns on the oven or the washing machine, and time features can't see that. The key point is that it beats a simple 'same as yesterday' baseline, with MAE 0.45 versus 0.54 kW. To improve it I'd add weather data or more lag features."

**8. What would you do next with more time?**
"I'd add temperature data, because heating clearly drives the winter peak. I'd try a few more lag features, like the last hour and last week, and compare against a gradient boosting model. I'd also tune the anomaly threshold with someone who could confirm real events."
