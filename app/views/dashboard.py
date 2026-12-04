import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from ui import C, header, insight, note, takeaway  # noqa: E402
from utils import TARGET, airport_label, load_airports, load_sample  # noqa: E402

header("Delay dashboard", "When, where and with which airlines U.S. domestic flights arrive 15 minutes or more late. "
       "Change the filters, and every number, chart and takeaway updates.")
df = load_sample()
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
qp = st.query_params

with st.container(border=True):
    c1, c2, c3, c4 = st.columns([1.3, 1.3, 1, 1])
    airlines_all = sorted(df.CARRIER_NAME.unique())
    airlines = c1.multiselect("Airline", airlines_all, default=[a for a in qp.get_all("airline") if a in airlines_all],
                              placeholder="All airlines")
    ap_all = df.ORIGIN.value_counts().index.tolist()
    origins = c2.multiselect("Departure airport", ap_all, default=[a for a in qp.get_all("from") if a in ap_all],
                             format_func=airport_label, placeholder="All airports")
    m_lo, m_hi = c3.select_slider("Months", options=MON, value=(MON[0], MON[-1]))
    h_lo, h_hi = c4.select_slider("Departure hour", options=list(range(24)), value=(0, 23), format_func=lambda h: f"{h:02d}h")
    note("🔗 The page address follows the airline and airport filters, so you can copy it to share this view.")
st.query_params.from_dict({"airline": airlines, "from": origins})

mi, ma = MON.index(m_lo) + 1, MON.index(m_hi) + 1
f = df[df.MONTH.between(mi, ma) & df.DEP_HOUR.between(h_lo, h_hi)]
if airlines:
    f = f[f.CARRIER_NAME.isin(airlines)]
if origins:
    f = f[f.ORIGIN.isin(origins)]
if len(f) < 300:
    st.warning("Too few flights match these filters. Please widen them.")
    st.stop()

overall = df[TARGET].mean()
rate = f[TARGET].mean()
k = st.columns(4)
k[0].metric("Flights (sample)", f"{len(f):,}", help="From a 250,000-flight random sample of the 6.9 million flights")
k[1].metric("Arrive 15+ min late", f"{rate:.1%}", f"{(rate - overall) * 100:+.1f} pts vs all" if abs(rate - overall) > .0005 else None,
            delta_color="inverse")
k[2].metric("Typical arrival", f"{f.ARR_DELAY.median():+.0f} min", help="Median arrival delay; negative = early")
k[3].metric("When late, typical delay", f"{f.loc[f[TARGET] == 1, 'ARR_DELAY'].median():.0f} min")

t_over, t_when, t_who, t_trend, t_corr, t_data = st.tabs([
    ":material/insights: Overview", ":material/schedule: When", ":material/flight: Airlines & airports",
    ":material/timeline: Day by day", ":material/grid_on: Relationships", ":material/table_rows: Data"])

mo = f.groupby("MONTH")[TARGET].agg(rate="mean", flights="size").reset_index()
mo["month"] = mo.MONTH.map(lambda m: MON[int(m) - 1])
hr = f.groupby("DEP_HOUR")[TARGET].agg(rate="mean", flights="size").reset_index()
car = f.groupby("CARRIER_NAME")[TARGET].agg(rate="mean", flights="size").query("flights >= 100").sort_values("rate")

with t_over:
    i1, i2, i3 = st.columns(3)
    with i1:
        insight("Typical flight", f"{f.ARR_DELAY.median():+.0f} min",
                f"Half of the flights arrive earlier than this; {rate:.0%} arrive 15+ minutes late.")
    with i2:
        w = mo.loc[mo.rate.idxmax()]
        insight("Worst month", w.month, f"{w.rate:.0%} of flights late, against {mo.rate.min():.0%} in the best month.", "warn")
    with i3:
        wh = hr[hr.flights >= 50].loc[lambda d: d.rate.idxmax()]
        insight("Riskiest departure hour", f"{int(wh.DEP_HOUR):02d}:00", f"{wh.rate:.0%} late. Delays build up during the day.", "bad")
    st.write("")
    a, b = st.columns(2)
    fig = px.bar(mo, x="month", y="rate", color="rate", color_continuous_scale=["#CCEFEA", C["amber"], C["red"]],
                 hover_data={"flights": ":,"}, labels={"rate": "Share late", "month": ""}, title="Share late by month")
    a.plotly_chart(fig.update_layout(coloraxis_showscale=False, yaxis_tickformat=".0%", height=330), width="stretch")
    dow = f.groupby("DAY_OF_WEEK")[TARGET].mean().rename(index=dict(enumerate("Mon Tue Wed Thu Fri Sat Sun".split())))
    b.plotly_chart(px.bar(x=dow.index, y=dow.values, labels={"x": "", "y": "Share late"}, title="Share late by weekday",
                          color_discrete_sequence=[C["teal"]]).update_layout(yaxis_tickformat=".0%", height=330), width="stretch")
    if len(mo) > 2:
        takeaway(f"**{w.month}** is the worst month in this view and **{mo.loc[mo.rate.idxmin()].month}** the best. Summer thunderstorms "
                 "and holiday travel push delays up; quiet shoulder months are the most reliable.")
    note("Each calendar month appears once in the data (Jan–Mar 2025, Oct–Dec 2025, Apr–Sep 2026), so month differences also "
         "contain that year's particular weather.")

with t_when:
    fig = px.bar(hr, x="DEP_HOUR", y="rate", color="rate", color_continuous_scale=["#CCEFEA", C["amber"], C["red"]],
                 hover_data={"flights": ":,"}, labels={"DEP_HOUR": "Scheduled departure hour", "rate": "Share late"},
                 title="Share of flights arriving late, by departure hour")
    st.plotly_chart(fig.update_layout(coloraxis_showscale=False, yaxis_tickformat=".0%", height=360), width="stretch")
    e = hr.set_index("DEP_HOUR").rate
    if {5, 6, 17, 18}.issubset(e.index):
        takeaway(f"Early flights (05–06h) are late {e.loc[5:6].mean():.0%} of the time; evening flights (17–20h) "
                 f"{e.loc[17:20].mean():.0%}, about {e.loc[17:20].mean() / e.loc[5:6].mean():.1f}× more. One late aircraft makes "
                 "every later flight it operates late too.")
    hol = f.assign(window=pd.cut(f.DAYS_TO_HOLIDAY, [-1, 1, 3, 7, 14], labels=["0–1 days", "2–3 days", "4–7 days", "8+ days"]))
    hh = hol.groupby("window", observed=True)[TARGET].mean().reset_index()
    st.plotly_chart(px.bar(hh, x="window", y=TARGET, labels={"window": "Days to the nearest U.S. public holiday", TARGET: "Share late"},
                           title="Around public holidays", color_discrete_sequence=[C["teal"]])
                    .update_layout(yaxis_tickformat=".0%", height=300), width="stretch")

with t_who:
    a, b = st.columns([1, 1.2])
    fig = px.bar(car, x="rate", y=car.index, orientation="h", hover_data={"flights": ":,"}, labels={"rate": "Share late", "y": ""},
                 color="rate", color_continuous_scale=["#CCEFEA", C["amber"], C["red"]], title="Share late by airline")
    fig.add_vline(x=overall, line_dash="dot", annotation_text="all flights", annotation_position="top")
    a.plotly_chart(fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%", height=470, yaxis_title=None), width="stretch")
    apl = load_airports()
    m = f.groupby("ORIGIN")[TARGET].agg(rate="mean", flights="size").reset_index().merge(apl, left_on="ORIGIN", right_on="IATA").query("flights >= 40")
    g = px.scatter_geo(m, lat="LAT", lon="LON", size="flights", color="rate", hover_name="AIRPORT_NAME",
                       hover_data={"rate": ":.0%", "flights": ":,", "LAT": False, "LON": False},
                       color_continuous_scale=["#10B981", "#FBBF24", C["red"]], scope="usa", title="Departure airports")
    b.plotly_chart(g.update_layout(height=470, coloraxis_colorbar=dict(title="late", tickformat=".0%")), width="stretch")
    if len(car) > 1:
        takeaway(f"Most punctual airline in this view: **{car.index[0]}** ({car.rate.iloc[0]:.0%} late). Least punctual: "
                 f"**{car.index[-1]}** ({car.rate.iloc[-1]:.0%}). The airline matters, but less than the time of day.")
    big = m.nlargest(15, "flights").sort_values("rate", ascending=False)
    st.dataframe(big[["IATA", "AIRPORT_NAME", "STATE", "flights", "rate"]].rename(
        columns={"IATA": "Code", "AIRPORT_NAME": "Airport", "STATE": "State", "flights": "Flights (sample)", "rate": "Share late"}),
        column_config={"Share late": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=0.5)},
        hide_index=True, width="stretch")

with t_trend:
    d = f.groupby("FL_DATE")[TARGET].mean()
    fig = px.scatter(x=d.index, y=d.values, labels={"x": "", "y": "Share late"}, title="Share late, day by day (each dot is one day)",
                     color=d.values, color_continuous_scale=["#10B981", "#FBBF24", C["red"]])
    for dt_, val in d.nlargest(3).items():
        fig.add_annotation(x=dt_, y=val, text=dt_.strftime("%d %b %Y"), showarrow=True, arrowhead=2, ay=-25, font=dict(size=11))
    st.plotly_chart(fig.update_layout(yaxis_tickformat=".0%", coloraxis_showscale=False, height=380), width="stretch")
    takeaway(f"The day matters more than anything else: the share of late flights ranges from {d.min():.0%} to {d.max():.0%}. "
             "Bad days cluster together (storms last several days), which is why yesterday's disruption helps the model.")

with t_corr:
    cols = ["ARR_DEL15", "DEP_HOUR", "DAYS_TO_HOLIDAY", "DISTANCE", "ORIGIN_HOURLY_DEPS", "ORIGIN_DAILY_DEPS", "ORIGIN_LAT",
            "ORIGIN_PREV_DAY_RATE", "DEST_PREV_DAY_RATE", "CARRIER_PREV_DAY_RATE", "NATIONAL_PREV_DAY_RATE"]
    method = st.segmented_control("Correlation", ["pearson", "spearman"], default="pearson",
                                  format_func=lambda m: {"pearson": "Pearson (straight-line)", "spearman": "Spearman (rank)"}[m])
    corr = f[cols].astype(float).corr(method=method or "pearson")
    st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
                    .update_layout(height=520), width="stretch")
    top = corr[TARGET].drop(TARGET).abs().sort_values(ascending=False)
    takeaway(f"The strongest link with arriving late is **{top.index[0]}** (r = {corr.loc[top.index[0], TARGET]:.2f}). Every single "
             "link is weak, so delays depend on many small factors at once, which is what a machine-learning model combines.")

with t_data:
    num = ["ARR_DELAY", "DISTANCE", "SCHED_DURATION", "DEP_HOUR", "ORIGIN_HOURLY_DEPS", "ORIGIN_PREV_DAY_RATE", TARGET]
    s = f[num].astype(float).describe().T
    s["variance"] = f[num].astype(float).var(); s["skewness"] = f[num].astype(float).skew()
    st.markdown("**Summary statistics** (centre, spread and shape)")
    st.dataframe(s.round(3), width="stretch")
    show = ["FL_DATE", "CARRIER_NAME", "ORIGIN", "DEST", "DEP_HOUR", "DISTANCE", "ARR_DELAY", TARGET]
    st.dataframe(f[show].head(300), hide_index=True, width="stretch")
    st.download_button("Download filtered rows (CSV)", f[show].to_csv(index=False).encode(), "flights_filtered.csv",
                       icon=":material/download:")
