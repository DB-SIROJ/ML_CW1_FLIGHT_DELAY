import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from ui import C, RISK, note, strip, takeaway, ticket, title  # noqa: E402
from utils import TARGET, airport_label, load_airports, load_sample  # noqa: E402

title("GATE C3", "Delay patterns", "When, where and with which airlines U.S. domestic flights land 15 minutes or more late. "
      "Open **Filters** to narrow the view; every number, chart and takeaway follows.")
df = load_sample()
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
qp = st.query_params

fc1, fc2 = st.columns([1, 5], vertical_alignment="center")
with fc1.popover("Filters", icon=":material/filter_list:", use_container_width=True):
    airlines_all = sorted(df.CARRIER_NAME.unique())
    airlines = st.multiselect("Airline", airlines_all, default=[a for a in qp.get_all("airline") if a in airlines_all], placeholder="All airlines")
    ap_all = df.ORIGIN.value_counts().index.tolist()
    origins = st.multiselect("Departure airport", ap_all, default=[a for a in qp.get_all("from") if a in ap_all],
                             format_func=airport_label, placeholder="All airports")
    m_lo, m_hi = st.select_slider("Months", options=MON, value=(MON[0], MON[-1]))
    h_lo, h_hi = st.select_slider("Departure hour", options=list(range(24)), value=(0, 23), format_func=lambda h: f"{h:02d}h")
st.query_params.from_dict({"airline": airlines, "from": origins})
chips = []
if airlines:
    chips.append("Airlines: " + ", ".join(airlines))
if origins:
    chips.append("From: " + ", ".join(origins))
if (m_lo, m_hi) != (MON[0], MON[-1]):
    chips.append(f"Months: {m_lo}–{m_hi}")
if (h_lo, h_hi) != (0, 23):
    chips.append(f"Hours: {h_lo:02d}–{h_hi:02d}h")
fc2.markdown(" ".join(f"<span class='gate' style='margin-right:.3rem'>{c}</span>" for c in chips) or
             "<span class='note'>Showing all flights (250,000-flight random sample). The page address follows the airline and airport filters.</span>",
             unsafe_allow_html=True)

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
strip([("Flights in view", f"{len(f):,}", "random sample of 6.9M"),
       ("Land 15+ min late", f"{rate:.1%}", f"{(rate - overall) * 100:+.1f} pts vs all flights" if abs(rate - overall) > .0005 else "same as all flights"),
       ("Typical arrival", f"{f.ARR_DELAY.median():+.0f} min", "median; negative = early"),
       ("When late, typical delay", f"{f.loc[f[TARGET] == 1, 'ARR_DELAY'].median():.0f} min", "median of late flights")])

view = st.pills("Section", ["Seasons", "Time of day", "Airlines & airports", "Day by day", "Relationships", "Data"],
                default="Seasons", label_visibility="collapsed") or "Seasons"
scale = ["#E8F5EC", RISK[1], RISK[2], RISK[3]]
mo = f.groupby("MONTH")[TARGET].agg(rate="mean", flights="size").reset_index()
mo["month"] = mo.MONTH.map(lambda m: MON[int(m) - 1])
hr = f.groupby("DEP_HOUR")[TARGET].agg(rate="mean", flights="size").reset_index()

if view == "Seasons":
    w, b_ = mo.loc[mo.rate.idxmax()], mo.loc[mo.rate.idxmin()]
    c = st.columns(3)
    with c[0]:
        ticket("WORST MONTH", w.month, f"{w.rate:.0%} of flights late.", tone="r")
    with c[1]:
        ticket("BEST MONTH", b_.month, f"{b_.rate:.0%} of flights late.", tone="g")
    with c[2]:
        hol = f.loc[f.DAYS_TO_HOLIDAY <= 1, TARGET].mean()
        ticket("AROUND HOLIDAYS", f"{hol:.0%} late", "within one day of a U.S. public holiday")
    fig = px.bar(mo, x="month", y="rate", color="rate", color_continuous_scale=scale, hover_data={"flights": ":,"},
                 labels={"rate": "Share late", "month": ""}, title="Share of flights landing late, by month")
    st.plotly_chart(fig.update_layout(coloraxis_showscale=False, yaxis_tickformat=".0%", height=360), width="stretch")
    takeaway(f"**{w.month}** is the worst month and **{b_.month}** the best. Summer thunderstorms and holiday travel push delays up; "
             "quiet shoulder months are the most reliable.")
    note("Each calendar month appears once (Jan–Mar 2025, Oct–Dec 2025, Apr–Sep 2026), so month differences also contain that year's weather.")

elif view == "Time of day":
    fig = px.bar(hr, x="DEP_HOUR", y="rate", color="rate", color_continuous_scale=scale, hover_data={"flights": ":,"},
                 labels={"DEP_HOUR": "Scheduled departure hour", "rate": "Share late"}, title="Share late by departure hour")
    st.plotly_chart(fig.update_layout(coloraxis_showscale=False, yaxis_tickformat=".0%", height=360), width="stretch")
    e = hr.set_index("DEP_HOUR").rate
    if {5, 6, 17, 18}.issubset(e.index):
        takeaway(f"Early flights (05–06h) are late {e.loc[5:6].mean():.0%} of the time; evening flights (17–20h) {e.loc[17:20].mean():.0%}, "
                 f"about {e.loc[17:20].mean() / e.loc[5:6].mean():.1f}× more. One late aircraft makes every later flight it operates late too.")
    a, b = st.columns(2)
    dow = f.groupby("DAY_OF_WEEK")[TARGET].mean().rename(index=dict(enumerate("Mon Tue Wed Thu Fri Sat Sun".split())))
    a.plotly_chart(px.bar(x=dow.index, y=dow.values, labels={"x": "", "y": "Share late"}, title="By weekday", color_discrete_sequence=[C["board"]])
                   .update_layout(yaxis_tickformat=".0%", height=300), width="stretch")
    hol = f.assign(window=pd.cut(f.DAYS_TO_HOLIDAY, [-1, 1, 3, 7, 14], labels=["0–1 d", "2–3 d", "4–7 d", "8+ d"]))
    hh = hol.groupby("window", observed=True)[TARGET].mean().reset_index()
    b.plotly_chart(px.bar(hh, x="window", y=TARGET, labels={"window": "days to nearest public holiday", TARGET: "Share late"},
                          title="Around public holidays", color_discrete_sequence=[C["yellow"]]).update_layout(yaxis_tickformat=".0%", height=300), width="stretch")

elif view == "Airlines & airports":
    car = f.groupby("CARRIER_NAME")[TARGET].agg(rate="mean", flights="size").query("flights >= 100").sort_values("rate")
    a, b = st.columns([1, 1.25])
    fig = px.bar(car, x="rate", y=car.index, orientation="h", hover_data={"flights": ":,"}, labels={"rate": "Share late", "y": ""},
                 color="rate", color_continuous_scale=scale, title="Share late by airline")
    fig.add_vline(x=overall, line_dash="dot", annotation_text="all flights", annotation_position="top")
    a.plotly_chart(fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%", height=480, yaxis_title=None), width="stretch")
    apl = load_airports()
    m = f.groupby("ORIGIN")[TARGET].agg(rate="mean", flights="size").reset_index().merge(apl, left_on="ORIGIN", right_on="IATA").query("flights >= 40")
    g = px.scatter_geo(m, lat="LAT", lon="LON", size="flights", color="rate", hover_name="AIRPORT_NAME",
                       hover_data={"rate": ":.0%", "flights": ":,", "LAT": False, "LON": False}, color_continuous_scale=RISK, scope="usa",
                       title="Departure airports (size = flights, colour = share late)")
    b.plotly_chart(g.update_layout(height=480, coloraxis_colorbar=dict(title="late", tickformat=".0%")), width="stretch")
    if len(car) > 1:
        takeaway(f"Most punctual airline: **{car.index[0]}** ({car.rate.iloc[0]:.0%} late). Least punctual: **{car.index[-1]}** "
                 f"({car.rate.iloc[-1]:.0%}). The airline matters, but less than the time of day.")
    big = m.nlargest(15, "flights").sort_values("rate", ascending=False)
    st.dataframe(big[["IATA", "AIRPORT_NAME", "STATE", "flights", "rate"]].rename(
        columns={"IATA": "Code", "AIRPORT_NAME": "Airport", "STATE": "State", "flights": "Flights (sample)", "rate": "Share late"}),
        column_config={"Share late": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=0.5)}, hide_index=True, width="stretch")

elif view == "Day by day":
    d = f.groupby("FL_DATE")[TARGET].mean()
    cal = d.reset_index().rename(columns={TARGET: "rate"})
    cal["week"] = cal.FL_DATE.dt.to_period("W").dt.start_time
    cal["dow"] = cal.FL_DATE.dt.day_name().str[:3]
    fig = px.density_heatmap(cal, x="week", y="dow", z="rate", histfunc="avg", color_continuous_scale=scale, nbinsx=len(cal.week.unique()),
                             category_orders={"dow": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]}, title="Calendar of delays (each cell = one day)")
    st.plotly_chart(fig.update_layout(height=320, coloraxis_colorbar=dict(title="late", tickformat=".0%"), xaxis_title=None, yaxis_title=None), width="stretch")
    worst = d.nlargest(5)
    st.markdown("**Worst days:** " + " · ".join(f"{k:%d %b %Y} ({v:.0%})" for k, v in worst.items()))
    takeaway(f"The day matters more than anything else: the share of late flights ranges from {d.min():.0%} to {d.max():.0%}. "
             "Bad days cluster together (storms last several days), which is why yesterday's disruption helps the model.")

elif view == "Relationships":
    cols = ["ARR_DEL15", "DEP_HOUR", "DAYS_TO_HOLIDAY", "DISTANCE", "ORIGIN_HOURLY_DEPS", "ORIGIN_DAILY_DEPS", "ORIGIN_LAT",
            "ORIGIN_PREV_DAY_RATE", "DEST_PREV_DAY_RATE", "CARRIER_PREV_DAY_RATE", "NATIONAL_PREV_DAY_RATE"]
    method = st.radio("Correlation", ["pearson", "spearman"], horizontal=True,
                      format_func=lambda m_: {"pearson": "Pearson (straight-line)", "spearman": "Spearman (rank)"}[m_])
    corr = f[cols].astype(float).corr(method=method)
    st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale=["#1F9D55", "#F5F3EE", "#E5484D"], zmin=-1, zmax=1, aspect="auto")
                    .update_layout(height=520), width="stretch")
    top = corr[TARGET].drop(TARGET).abs().sort_values(ascending=False)
    takeaway(f"The strongest link with landing late is **{top.index[0]}** (r = {corr.loc[top.index[0], TARGET]:.2f}). Every single link is weak, "
             "so delays depend on many small factors at once, which a machine-learning model combines.")
    agg = (f.groupby(["ORIGIN", "FL_DATE"]).agg(yesterday=("ORIGIN_PREV_DAY_RATE", "first"), today=(TARGET, "mean"), n=(TARGET, "size"))
           .query("n >= 15").dropna())
    st.plotly_chart(px.scatter(agg, x="yesterday", y="today", opacity=.35, color_discrete_sequence=[C["board"]],
                               labels={"yesterday": "Airport's disruption share yesterday", "today": "Share of today's departures late"},
                               title="Each dot = one airport on one day").update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=380), width="stretch")

else:
    num = ["ARR_DELAY", "DISTANCE", "SCHED_DURATION", "DEP_HOUR", "ORIGIN_HOURLY_DEPS", "ORIGIN_PREV_DAY_RATE", TARGET]
    s = f[num].astype(float).describe().T
    s["variance"] = f[num].astype(float).var(); s["skewness"] = f[num].astype(float).skew()
    st.markdown("**Summary statistics** (centre, spread and shape)")
    st.dataframe(s.round(3), width="stretch")
    dd = f.ARR_DELAY.clip(-60, 180)
    fig = px.histogram(dd, nbins=120, title="Arrival delay (minutes, cut at −60 and 180)", color_discrete_sequence=[C["board"]])
    fig.add_vline(x=15, line_dash="dot", line_color=C["red"], annotation_text="15-minute line")
    st.plotly_chart(fig.update_layout(showlegend=False, height=300), width="stretch")
    show = ["FL_DATE", "CARRIER_NAME", "ORIGIN", "DEST", "DEP_HOUR", "DISTANCE", "ARR_DELAY", TARGET]
    st.dataframe(f[show].head(300), hide_index=True, width="stretch")
    st.download_button("Download filtered rows (CSV)", f[show].to_csv(index=False).encode(), "flights_filtered.csv", icon=":material/download:")
