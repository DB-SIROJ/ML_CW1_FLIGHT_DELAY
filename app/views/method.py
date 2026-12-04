import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler  # noqa: E402

from ui import C, GLOSSARY, note, section, takeaway, ticket, title  # noqa: E402
from utils import HIGH_CARD_CATEGORICAL, LOW_CARD_CATEGORICAL, TARGET, facts, load_metadata, load_metric_tables, load_sample  # noqa: E402

F = facts()
meta = load_metadata()
log = meta["clean_log"]
df = load_sample()
test = load_metric_tables()[0]
auc = test.loc[meta["final_model"], "ROC-AUC"]

title("GATE F6", "Data & method", "Where the data comes from, how it was cleaned and prepared, and what the model can and cannot do.")
view = st.pills("Section", ["The data", "Preparation steps", "Limitations & ethics", "Glossary"], default="The data",
                label_visibility="collapsed") or "The data"
t_data = st.container() if view == "The data" else None
t_prep = st.container() if view == "Preparation steps" else None
t_limits = st.container() if view == "Limitations & ethics" else None
t_gloss = st.container() if view == "Glossary" else None

if t_data:
  with t_data:
    i = st.columns(3)
    with i[0]:
        ticket("RAW RECORDS", f"{F['n_raw']:,}", "12 monthly files, one per calendar month")
    with i[1]:
        ticket("FLIGHTS MODELLED", f"{F['n_flights']:,}", f"{F['n_excluded']:,} cancelled or diverted flights set aside")
    with i[2]:
        ticket("AIRPORTS · AIRLINES", f"{F['n_airports']} · 14", "Joined with the OurAirports database")
    st.write("")
    st.markdown(f"""
| Source | What it contains | Licence |
|---|---|---|
| [U.S. Bureau of Transportation Statistics: Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/) | Every domestic flight of the large U.S. airlines, {F['period']}: date, airline, airports, scheduled times, distance, arrival delay, cancellation and diversion flags | U.S. Government work, public domain |
| [OurAirports](https://github.com/davidmegginson/ourairports-data) | Location, altitude, size and state of each airport | Public domain |
| BTS carrier lookup table | Airline names for the 2-letter codes | Public domain |
""")
    note("The months are not one continuous year: April–September 2025 and January–March 2026 are missing. Every calendar month "
         "is present once, so every season is covered.")
    section("M", "Method in one minute")
    ticket("STEP 1", "The question", "Will a flight arrive 15+ minutes late? Supervised binary classification; about one flight in five is late.")
    ticket("STEP 2", "Only pre-departure information", "Timetable, airline, airports, airport busyness, holidays and yesterday's disruption.")
    ticket("STEP 3", "Split by date", f"Learn on {F['train_from']} – {F['train_to']}, tune on {F['val_from']} – {F['val_to']}, "
         f"grade once on {F['test_from']} – {F['test_to']}.")
    ticket("STEP 4", "Four models", "Logistic Regression, Decision Tree, Random Forest and LightGBM, each tuned by randomised search.")
    ticket("STEP 5", "Honest metrics", "PR-AUC (main), ROC-AUC, recall, specificity, precision, F1 and the Brier score, with bootstrap confidence intervals.")

if t_prep:
  with t_prep:
    seg = st.pills("Step", ["1 Clean", "2 Missing values", "3 Outliers", "4 New features", "5 Encode & scale", "6 Split"],
                               default="1 Clean") or "1 Clean"
    if seg.startswith("1"):
        a, b = st.columns([3, 2])
        with a:
            st.markdown(f"""
**Why:** wrong or duplicated records teach the model wrong patterns.

**Checked on all {log['rows_in']:,} records:**
- Exact duplicate rows → **{log['exact_duplicates_removed']} removed**
- Impossible clock times (e.g. 14:75) → {log['invalid_clock_times_removed']} found
- Impossible combinations (origin = destination, distance ≤ 0, cancelled *and* diverted) → {log['impossible_records_removed']} found
- "Late" flag disagreeing with the delay minutes → {log['target_inconsistencies_corrected']} found

**A real problem found when joining the two sources:** Palm Beach airport (PBI) has been re-coded in the airport
database, so many flights would have lost their airport information. It was matched through its international code (KPBI) instead.
""")
        with b:
            funnel = pd.DataFrame({"stage": ["Raw records", "After cleaning", "Operated flights"], "rows": [log["rows_in"], log["rows_out"], F["n_flights"]]})
            st.plotly_chart(px.funnel(funnel, x="rows", y="stage", title="Rows at each stage", color_discrete_sequence=[C["teal"]])
                            .update_layout(height=300), width="stretch")
    elif seg.startswith("2"):
        st.markdown(f"""
| Where values are missing | Why | What was done |
|---|---|---|
| Arrival delay of **{F['n_excluded']:,} cancelled or diverted** flights | These flights never arrived, so an arrival delay does not exist | Set aside: predicting cancellations is a different question |
| "Yesterday's disruption" on the **first day of each monthly block** | No earlier day in the data | Filled with the **median** inside the model pipeline |
""")
        col = "ORIGIN_PREV_DAY_RATE"
        choice = st.segmented_control("Try another way of filling the gaps", ["Median (used)", "Mean", "Zero"], default="Median (used)") or "Median (used)"
        val = {"Median (used)": df[col].median(), "Mean": df[col].mean(), "Zero": 0.0}[choice]
        st.plotly_chart(px.histogram(df[col].fillna(val), nbins=60, color_discrete_sequence=[C["teal"]],
                                     title=f"Yesterday's disruption share, gaps filled with {val:.2f}", labels={"value": "share disrupted"})
                        .update_layout(showlegend=False, height=320), width="stretch")
        takeaway("The median is not pulled up by a few very bad days, so it represents a normal day better than the mean; zero would "
                 "wrongly pretend nothing went wrong.")
    elif seg.startswith("3"):
        c1, c2 = st.columns(2)
        var = c1.selectbox("Variable", ["DISTANCE", "ORIGIN_HOURLY_DEPS", "ARR_DELAY"],
                           format_func=lambda x: {"DISTANCE": "Distance (miles)", "ORIGIN_HOURLY_DEPS": "Departures in the same hour",
                                                  "ARR_DELAY": "Arrival delay (minutes)"}[x])
        how = c2.segmented_control("Treatment", ["None", "Log transform", "Cap at IQR fence"], default="None") or "None"
        x = df[var].astype(float)
        if how == "Log transform":
            x = np.sign(x) * np.log1p(x.abs())
        elif how == "Cap at IQR fence":
            q1, q3 = x.quantile([.25, .75]); x = x.clip(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
        a, b = st.columns([3, 2])
        a.plotly_chart(px.histogram(x, nbins=80, title=f"{how}: skewness = {x.skew():.2f}", color_discrete_sequence=[C["teal"]])
                       .update_layout(showlegend=False, height=320), width="stretch")
        q1, q3 = df[var].quantile([.25, .75]); fence = q3 + 1.5 * (q3 - q1)
        b.metric("Above the outlier fence", f"{(df[var] > fence).mean():.1%}", help=f"Fence = Q3 + 1.5×IQR = {fence:,.0f}")
        b.markdown("**Decision:** the extreme values are real (long Hawaii flights, busy hubs, storm delays), so none were deleted. "
                   "Distance and busyness were log-transformed. Arrival delay only defines 'late or not'.")
    elif seg.startswith("4"):
        feats = pd.DataFrame([
            ("Time of day (circular)", "Hour as sine/cosine so 23:00 sits next to 00:00", "Delays build up during the day"),
            ("Day of week, weekend, days to holiday", "From the date and the U.S. holiday calendar", "Weekly patterns and holiday peaks"),
            ("Distance, duration, overnight flag", "From the timetable", "Long flights can make up time in the air"),
            ("Airport busyness", "Flights scheduled at the airport in the same hour and day", "Busy hours mean runway queues"),
            ("Airport location, altitude, size, state", "Joined from OurAirports", "Snow in the north, thunderstorms in the south"),
            ("Yesterday's disruption", "Share of yesterday's flights late, cancelled or diverted (origin, destination, airline, nationwide)",
             "Storms and meltdowns last several days"),
        ], columns=["Feature", "How it is made", "Why it helps"])
        st.dataframe(feats, width="stretch", hide_index=True)
        st.warning("**Deliberately not used:** delay minutes and cancellation flags (outcomes, so data leakage), day of month (memorises "
                   "storm days) and month (August and September appear only in the test period).", icon=":material/block:")
    elif seg.startswith("5"):
        card = pd.Series({c: df[c].nunique() for c in LOW_CARD_CATEGORICAL + HIGH_CARD_CATEGORICAL})
        st.markdown(f"""
- **Few categories** (14 airlines, 5 times of day) → **one-hot encoding**: one yes/no column each.
- **Many categories** (airports, ≈ {card['ROUTE']:,} routes in the sample) → **target encoding**: each value becomes its average delay rate,
  computed on *other* parts of the training data (5-fold cross-fitting), so a flight never sees its own answer.
- **Numbers** → **StandardScaler** (logistic regression needs comparable scales; trees do not care).
""")
        sname = st.segmented_control("Compare scalers", ["StandardScaler (used)", "MinMaxScaler", "RobustScaler"], default="StandardScaler (used)") or "StandardScaler (used)"
        cols = ["LOG_DISTANCE", "SCHED_DURATION", "LOG_ORIGIN_HOURLY_DEPS", "ORIGIN_ELEV"]
        sc = {"StandardScaler (used)": StandardScaler(), "MinMaxScaler": MinMaxScaler(), "RobustScaler": RobustScaler()}[sname]
        scaled = pd.DataFrame(sc.fit_transform(df[cols].fillna(df[cols].median())), columns=cols)
        a, b = st.columns(2)
        a.plotly_chart(px.box(df[cols].melt(), x="variable", y="value", points=False, title="Before", color_discrete_sequence=[C["grey"]]), width="stretch")
        b.plotly_chart(px.box(scaled.melt(), x="variable", y="value", points=False, title=f"After {sname}", color_discrete_sequence=[C["teal"]]), width="stretch")
    else:
        split = pd.DataFrame(meta["split"]).T
        st.dataframe(split, width="stretch")
        d = df.groupby("FL_DATE")[TARGET].mean().reset_index()
        d["set"] = np.where(d.FL_DATE < F["train_end"], "Training", np.where(d.FL_DATE < F["val_end"], "Validation", "Test"))
        st.plotly_chart(px.scatter(d, x="FL_DATE", y=TARGET, color="set", labels={TARGET: "share late", "FL_DATE": ""},
                                   color_discrete_map={"Training": C["teal"], "Validation": C["amber"], "Test": C["red"]},
                                   title="Which days were used for what").update_layout(yaxis_tickformat=".0%", height=340), width="stretch")
        takeaway("Splitting by date mimics real use: the model always predicts days it has not seen. A random shuffle would leak "
                 "same-day weather between training and testing and overstate the scores.")

if t_limits:
  with t_limits:
    a, b = st.columns(2, gap="medium")
    with a:
        section("!", "What the model cannot do")
        st.markdown(f"""
- **No weather data.** Same-day storms are the biggest cause of delays, so the model notices them a day late, through yesterday's disruption.
- **Gaps in the timeline.** Each season is seen in only one year, so seasonal patterns contain that year's weather.
- **No aircraft rotation.** Tail numbers are not in the data, so the model cannot see whether the incoming aircraft is already late.
- **Moderate accuracy.** ROC-AUC ≈ {auc:.2f}: clearly better than guessing, but it should support decisions, not make them.
""")
    with b:
        section("✓", "Responsible use")
        st.markdown("""
- **No personal data.** The records describe flights, not passengers.
- **Fairness.** The model is less accurate for some airlines; publishing raw risk scores could unfairly hurt their reputation.
- **Automation bias.** Probabilities are always shown with their reasons and limits, so people do not over-trust one number.
- **Feedback loops.** If airlines act on the predictions, delay patterns change, so the model must be monitored and retrained.
""")

if t_gloss:
  with t_gloss:
    cols = st.columns(2)
    for i, (k_, v) in enumerate(GLOSSARY.items()):
        cols[i % 2].markdown(f"**{k_}**  \n{v}")
    st.code("pip install -r requirements.txt\nstreamlit run app/Home.py", language="bash")
