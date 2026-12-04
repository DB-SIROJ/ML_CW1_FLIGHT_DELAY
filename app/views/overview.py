import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ui import C, callout, risk_colour, section, strip, takeaway, ticket  # noqa: E402
from utils import (CARRIER_NAMES, TARGET, build_feature_row, condition_rates, facts, load_metadata,  # noqa: E402
                   load_metric_tables, load_model, load_sample)

df = load_sample()
F = facts()
meta = load_metadata()
test, *_ = load_metric_tables()
best = meta["final_model"]
r = test.loc[best]
thr = float(meta["threshold"])
model = load_model()
tomorrow = dt.date.today() + dt.timedelta(days=1)


@st.cache_data(ttl=3600)
def departures(day: dt.date) -> pd.DataFrame:
    """Twelve typical flights on busy routes, scored by the model for `day` under normal conditions."""
    top = df.groupby(["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]).size().nlargest(80).reset_index()
    picks = top.groupby("ORIGIN").head(1).head(12)
    hours = [6, 7, 8, 9, 11, 12, 14, 15, 17, 18, 19, 20]
    rows = []
    for (_, rr), h in zip(picks.iterrows(), hours):
        dur = int(df[(df.ORIGIN == rr.ORIGIN) & (df.DEST == rr.DEST)].SCHED_DURATION.median())
        arr = (h * 60 + 15 + dur) % 1440
        prev = condition_rates(rr.ORIGIN, rr.DEST, rr.OP_UNIQUE_CARRIER, "⛅ Normal")
        X, _ = build_feature_row(rr.OP_UNIQUE_CARRIER, rr.ORIGIN, rr.DEST, day, h * 100 + 15, (arr // 60) * 100 + arr % 60, *prev.values())
        rows.append({"time": f"{h:02d}:15", "carrier": rr.OP_UNIQUE_CARRIER, "from": rr.ORIGIN, "to": rr.DEST,
                     "risk": float(model.predict_proba(X)[:, 1][0])})
    return pd.DataFrame(rows).sort_values("time")


left, right = st.columns([1, 1.15], gap="large", vertical_alignment="center")
with left:
    st.markdown('<span class="gate">GATE A1 <span>· MACHINE LEARNING COURSEWORK · 00017497</span></span>', unsafe_allow_html=True)
    st.markdown(f"<h1 style='font-size:3rem;line-height:1.05;margin:.6rem 0 .8rem 0'>Will your flight<br>be <span style='background:{C['yellow']};"
                f"padding:0 .25rem'>on time?</span></h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='font-size:1.08rem;color:#4A4A4F;max-width:30rem'>A model trained on <b>{F['n_flights'] / 1e6:.1f} million</b> U.S. "
                f"domestic flights estimates, before departure, the chance that a flight lands <b>15 minutes or more late</b>. "
                f"It warns about <b>{r['TPR (Recall)']:.0%}</b> of late flights in advance.</p>", unsafe_allow_html=True)
    with st.container(key="hero_cta"):
        a, b = st.columns(2)
        a.page_link("views/checker.py", label="Check my flight", icon=":material/search:", use_container_width=True)
        b.page_link("views/dashboard.py", label="See delay patterns", icon=":material/bar_chart:", use_container_width=True)
with right:
    dep = departures(tomorrow)
    rows = ""
    for _, d in dep.iterrows():
        col = risk_colour(d.risk, thr)
        status = "DELAY RISK" if d.risk >= thr else "LOW RISK"
        flaps = "".join(f'<span class="flap">{ch}</span>' for ch in d["to"])
        rows += (f"<tr><td class='y'>{d.time}</td><td>{d.carrier}</td><td>{d['from']}</td><td>{flaps}</td>"
                 f"<td><span class='status' style='background:{col};color:#111'>{status}</span></td><td class='y'>{d.risk:.0%}</td></tr>")
    st.markdown(f"""<div class="board"><div class="head"><span>✈ DEPARTURES · {tomorrow:%a %d %b %Y}</span><span>PREDICTED</span></div>
<table><tr><th>TIME</th><th>AIRLINE</th><th>FROM</th><th>TO</th><th>STATUS</th><th>RISK</th></tr>{rows}</table></div>""",
                unsafe_allow_html=True)
    st.caption(f"Typical flights on busy routes, scored live by the model for tomorrow, assuming a normal day before. "
               f"Risk = chance of landing 15+ minutes late; DELAY RISK = above the model's alarm level ({thr:.0%}). "
               "These are estimates, not real flight statuses.")

st.write("")
strip([("Flights analysed", f"{F['n_flights'] / 1e6:.2f}M", f"{F['n_raw']:,} records, 12 monthly files"),
       ("Land 15+ min late", f"{df[TARGET].mean():.1%}", "about one flight in five"),
       ("Ranking quality", f"{r['ROC-AUC']:.2f}", "ROC-AUC on unseen months (0.5 = guessing)"),
       ("Alarms that are right", f"{r['Precision']:.0%}", f"vs {test.loc['Baseline (prior)', 'PR-AUC']:.0%} if random")])

section("01", "What you can do here")
c = st.columns(4)
items = [("CHECK", "Check a flight", "Enter airline, route, date and time. Get the delay risk, why, and how to lower it.", "views/checker.py"),
         ("EXPLORE", "Delay patterns", "When, where and with which airlines flights run late, with a takeaway under every chart.", "views/dashboard.py"),
         ("EVALUATE", "How good is the model?", "Four models compared on flights they never saw: curves, thresholds, weak spots.", "views/performance.py"),
         ("BUILD", "Train your own", "Pick the inputs and an algorithm, train it live and compare your runs.", "views/lab.py")]
for i, (col, (tag, h, t, link)) in enumerate(zip(c, items)):
    with col, st.container(key=f"card_{i}", height="stretch"):
        ticket(tag, h, t)
        st.page_link(link, label={"CHECK": "Open checker", "EXPLORE": "Open patterns", "EVALUATE": "Open evaluation", "BUILD": "Open lab"}[tag], icon=":material/arrow_forward:")

section("02", "How the model was built")
c = st.columns(4)
steps = [("DATA", "Collect", f"Twelve monthly files from the U.S. Bureau of Transportation Statistics ({F['period']}), joined with an airport database."),
         ("PREPARE", "Clean & enrich", "Fixed errors and a mismatched airport code, set cancelled flights aside, added time of day, holidays, airport busyness and yesterday's disruption."),
         ("TRAIN", "Four models", "Logistic Regression, Decision Tree, Random Forest and LightGBM, each tuned on a separate validation month."),
         ("TEST", "Honest grade", f"Graded once on the newest {F['test_rows']:,} flights ({F['test_from']} – {F['test_to']}). Chosen: {best}, narrowly ahead.")]
for col, (tag, h, t) in zip(c, steps):
    with col:
        ticket(tag, h, t)

h = df.groupby("DEP_HOUR")[TARGET].mean()
st.write("")
takeaway(f"Flights leaving 17:00–20:59 land late {h.loc[17:20].mean():.0%} of the time, about {h.loc[17:20].mean() / h.loc[5:6].mean():.1f}× more "
         f"often than first-wave flights at 05:00–06:59 ({h.loc[5:6].mean():.0%}). Delays snowball through the day.")
callout("Airline codes on the board: " + ", ".join(f"{k} = {v}" for k, v in CARRIER_NAMES.items()) + ".", "KEY")
