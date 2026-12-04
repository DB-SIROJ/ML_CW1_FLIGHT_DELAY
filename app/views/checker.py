import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from ui import C, header, note, takeaway  # noqa: E402
from utils import (ALL_FEATURES, CARRIER_NAMES, CONDITION_LEVELS, TARGET, airport_label, build_feature_row,  # noqa: E402
                   condition_rates, facts, load_airports, load_metadata, load_model, load_routes, load_sample,
                   prev_day_rates)

header("Delay checker", "Describe a flight and the final model estimates the chance that it arrives **15 minutes or more "
       "late**, explains why, and shows what would lower the risk. The result updates as you type.")

model = load_model()
meta = load_metadata()
thr = float(meta["threshold"])
ap = load_airports().set_index("IATA")
routes = load_routes()
sample = load_sample()
base_rate = float(sample[TARGET].mean())
F = facts()
qp = st.query_params
today = dt.date.today()

GROUP_OF = {
    "Time of day": ["DEP_HOUR", "ARR_HOUR", "DEP_TIME_BLOCK"],
    "Day of week & holidays": ["DAY_OF_WEEK", "IS_WEEKEND", "DAYS_TO_HOLIDAY"],
    "Yesterday's disruption": ["PREV_DAY_RATE"],
    "Airline": ["OP_UNIQUE_CARRIER", "CARRIER_DAILY_SHARE"],
    "Airport busyness": ["HOURLY_DEPS", "HOURLY_ARRS", "DAILY_DEPS"],
    "Airports & route": ["ORIGIN", "DEST", "ROUTE", "DISTANCE", "SCHED_DURATION", "OVERNIGHT"],
}


def predict(X: pd.DataFrame) -> float:
    return float(model.predict_proba(X)[:, 1][0])


def contributions(X: pd.DataFrame) -> pd.Series:
    pre, est = model.named_steps["pre"], model.named_steps["model"]
    if not hasattr(est, "booster_"):
        return pd.Series(dtype=float)
    contrib = est.predict(pre.transform(X), pred_contrib=True)[0][:-1]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    out = {}
    for n, v in zip(names, contrib):
        g = next((g for g, keys in GROUP_OF.items() if any(k in n for k in keys)), "Other")
        out[g] = out.get(g, 0.0) + float(v)
    return pd.Series(out).sort_values(key=abs, ascending=False)


def qp_get(key, default):
    return qp.get(key, default)


def hhmm(t: dt.time) -> int:
    return t.hour * 100 + t.minute


# ------------------------------------------------------------------ inputs (left) / result (right)
left, right = st.columns([1.12, 1], gap="medium")
with left:
    with st.container(border=True):
        st.markdown("**Describe the flight**")
        c1, c2 = st.columns(2)
        carriers = list(CARRIER_NAMES)
        carrier = c1.selectbox("Airline", carriers, index=carriers.index(qp_get("airline", "DL")) if qp_get("airline", "DL") in carriers else 0,
                               format_func=lambda c: f"{CARRIER_NAMES[c]} ({c})")
        origins = sorted(routes.ORIGIN.unique())
        o0 = qp_get("from", "ATL")
        origin = c2.selectbox("From", origins, index=origins.index(o0) if o0 in origins else 0, format_func=airport_label)
        dests = sorted(routes.loc[routes.ORIGIN == origin, "DEST"].unique())
        d0 = qp_get("to", "LGA")
        dest = st.selectbox("To", dests, index=dests.index(d0) if d0 in dests else 0, format_func=airport_label,
                            help="Only airports with direct flights from the departure airport are listed.")
        c3, c4, c5 = st.columns(3)
        try:
            date0 = dt.date.fromisoformat(qp_get("date", ""))
        except ValueError:
            date0 = today + dt.timedelta(days=1)
        date = c3.date_input("Date", date0, min_value=dt.date(2025, 1, 2), max_value=today + dt.timedelta(days=365))
        dep = c4.time_input("Departs (local)", dt.time.fromisoformat(qp_get("dep", "17:30")), step=300)
        dist0 = float(routes.set_index(["ORIGIN", "DEST"]).DISTANCE.get((origin, dest), 800))
        arr_default = (dt.datetime.combine(date, dep) + dt.timedelta(minutes=int(dist0 / 8 + 30))).time()
        arr = c5.time_input("Arrives (local)", dt.time.fromisoformat(qp["arr"]) if "arr" in qp else arr_default, step=300,
                            help="Pre-filled with a typical flight time; change it if you know the schedule.")

        prev, is_actual = prev_day_rates(origin, dest, carrier, date)
        yday = pd.Timestamp(date) - pd.Timedelta(days=1)
        if is_actual:
            st.markdown(f"**Day before the flight ({yday:%d %b %Y})** · looked up in the data")
            cond = None
        else:
            cond = st.segmented_control(f"How is U.S. air travel on the day before ({'today' if yday.date() == today else f'{yday:%d %b}'})?",
                                        list(CONDITION_LEVELS), default=qp_get("cond", "⛅ Normal") if qp_get("cond", "") in CONDITION_LEVELS else "⛅ Normal",
                                        help="Not in the data for this date. Pick what the news, the weather forecast or your airline's app says. "
                                             "Each option uses that airport's and airline's own history.")
            prev = condition_rates(origin, dest, carrier, cond or "⛅ Normal")
        m = st.columns(4)
        for col, (lab, key) in zip(m, [(f"From {origin}", "origin"), (f"To {dest}", "dest"), ("Airline", "carrier"), ("All U.S.", "national")]):
            col.markdown(f"<div style='font-size:.75rem;color:#64748B'>{lab}</div><div style='font-weight:700;font-size:1.05rem'>"
                         f"{prev[key]:.0%}</div>", unsafe_allow_html=True)
        note("Share of flights delayed 15+ min, cancelled or diverted on the day before the flight.")
    st.query_params.from_dict({"airline": carrier, "from": origin, "to": dest, "date": str(date), "dep": f"{dep:%H:%M}",
                               "arr": f"{arr:%H:%M}", **({"cond": cond} if cond else {})})
    note("🔗 The page address follows your inputs, so you can copy it to share this exact estimate.")

X, dist = build_feature_row(carrier, origin, dest, date, hhmm(dep), hhmm(arr), prev["origin"], prev["dest"], prev["carrier"], prev["national"])
p = predict(X)
high = max(thr * 1.6, 0.40)
level, chip_bg = (("High risk", C["red"]) if p >= high else ("Elevated risk", C["amber"]) if p >= thr else ("Low risk", C["green"]))
route_hist = sample[(sample.ORIGIN == origin) & (sample.DEST == dest)]
route_rate = route_hist[TARGET].mean() if len(route_hist) >= 30 else np.nan

with right:
    o, d_ = ap.loc[origin], ap.loc[dest]
    pos = min(max(p / 0.6, 0), 1) * 100
    tpos = min(thr / 0.6, 1) * 100
    route_txt = f"{route_rate:.0%} late ({len(route_hist)} sample flights)" if not np.isnan(route_rate) else "too few flights in the sample"
    st.markdown(f"""
<div class="pass">
  <div class="route">
    <div><div class="code">{origin}</div><div class="city">{o.AIRPORT_NAME}</div></div>
    <div class="plane">✈<br>{dist:,.0f} mi</div>
    <div style="text-align:right"><div class="code">{dest}</div><div class="city" style="margin-left:auto">{d_.AIRPORT_NAME}</div></div>
  </div>
  <div class="k">Chance of arriving 15+ min late</div>
  <div class="big">{p:.0%}</div>
  <span class="chip" style="background:{chip_bg};color:white">{level}</span>
  <span style="font-size:.8rem;color:#9DB7C5;margin-left:.4rem">{p / base_rate:.1f}× an average flight</span>
  <div class="meter"><div class="thr" style="left:{tpos:.1f}%"></div><div class="dot" style="left:calc({pos:.1f}% - 2px)"></div></div>
  <div class="scale"><span>0 %</span><span>alarm at {thr:.0%}</span><span>60 %+</span></div>
  <div style="height:.6rem"></div>
  <div class="row"><span>Flight</span><span>{CARRIER_NAMES[carrier]} · {pd.Timestamp(date):%a %d %b %Y}</span></div>
  <div class="row"><span>Schedule</span><span>{dep:%H:%M} → {arr:%H:%M}</span></div>
  <div class="row"><span>Average flight</span><span>{base_rate:.0%} late</span></div>
  <div class="row"><span>This route, historically</span><span>{route_txt}</span></div>
  <div class="row"><span>Verdict</span><span>{"likely delayed" if p >= thr else "likely on time"}</span></div>
</div>""", unsafe_allow_html=True)
    if not is_actual:
        note(f"Patterns were learned from 12 months of flights ({F['period']}); for new dates the model assumes they still hold.")

# ------------------------------------------------------------------ what would change the risk?
st.subheader("What would change the risk?")
dur = (arr.hour * 60 + arr.minute) - (dep.hour * 60 + dep.minute)


def shifted(h: int):
    am = (h * 60 + dep.minute + dur) % 1440
    return h * 100 + dep.minute, (am // 60) * 100 + am % 60


cards = []
d7, a7 = shifted(7)
cards.append(("Depart at 07:xx", predict(build_feature_row(carrier, origin, dest, date, d7, a7, *prev.values())[0]), "first wave of the day"))
if dep.hour >= 9:
    d3, a3 = shifted(dep.hour - 3)
    cards.append(("3 hours earlier", predict(build_feature_row(carrier, origin, dest, date, d3, a3, *prev.values())[0]),
                  f"{dep.hour - 3:02d}:{dep.minute:02d} instead of {dep:%H:%M}"))
calm = condition_rates(origin, dest, carrier, "🌤️ Calm")
cards.append(("After a calm day", predict(build_feature_row(carrier, origin, dest, date, hhmm(dep), hhmm(arr), *calm.values())[0]),
              "clear weather the day before"))
bad = condition_rates(origin, dest, carrier, "⛈️ Severe")
cards.append(("After a storm day", predict(build_feature_row(carrier, origin, dest, date, hhmm(dep), hhmm(arr), *bad.values())[0]),
              "major disruption the day before"))
flown_by = route_hist.OP_UNIQUE_CARRIER.value_counts()
alts = [c for c in flown_by.index if c != carrier and c in CARRIER_NAMES][:5]
if alts:
    best_alt = min(alts, key=lambda c: predict(build_feature_row(c, origin, dest, date, hhmm(dep), hhmm(arr), *prev.values())[0]))
    cards.append((f"With {CARRIER_NAMES[best_alt]}", predict(build_feature_row(best_alt, origin, dest, date, hhmm(dep), hhmm(arr), *prev.values())[0]),
                  "most punctual other airline on this route"))
cols = st.columns(len(cards))
for col, (k_, v, desc) in zip(cols, cards):
    diff = (v - p) * 100
    cls, arrow = ("up", "▲") if diff > 0.5 else (("down", "▼") if diff < -0.5 else ("same", "■"))
    col.markdown(f'<div class="whatif"><div class="k">{k_}</div><div class="v">{v:.0%}</div>'
                 f'<div class="{cls}">{arrow} {diff:+.0f} pts</div><div class="d">{desc}</div></div>', unsafe_allow_html=True)
note("Each card changes one input and asks the model again. It shows how the model behaves, not a guarantee.")

# ------------------------------------------------------------------ why + other times
a, b = st.columns([1, 1.15], gap="medium")
with a:
    st.subheader("Why this risk?")
    g = contributions(X)
    if len(g):
        mx = g.abs().max() or 1
        rows = []
        for name, v in g.items():
            w = abs(v) / mx * 50
            left_pos = 50 if v >= 0 else 50 - w
            color = C["red"] if v > 0 else C["green"]
            rows.append(f'<div class="driver"><span>{name}</span><div class="track"><div class="mid"></div>'
                        f'<div class="bar" style="left:{left_pos:.1f}%;width:{w:.1f}%;background:{color}"></div></div>'
                        f'<span class="val" style="color:{color}">{"raises" if v > 0 else "lowers"}</span></div>')
        st.markdown("".join(rows), unsafe_allow_html=True)
        up = g[g > 0]
        note("Bars show how much each group of factors pushes this flight's risk above (red) or below (green) an average flight "
             "(SHAP values from the LightGBM model).")
        if len(up):
            takeaway(f"The biggest factor raising this flight's risk is **{up.idxmax().lower()}**.")
with b:
    st.subheader("Same flight, other departure times")
    hours = list(range(5, 24))
    probs = []
    for h in hours:
        dh, ah = shifted(h)
        probs.append(predict(build_feature_row(carrier, origin, dest, date, dh, ah, *prev.values())[0]))
    fig = go.Figure(go.Bar(x=[f"{h:02d}" for h in hours], y=probs,
                           marker_color=[C["amber"] if h == dep.hour else ("#9ADBD1" if pr < thr else "#F6B8B0") for h, pr in zip(hours, probs)],
                           hovertemplate="%{x}:00 → %{y:.0%}<extra></extra>"))
    fig.add_hline(y=thr, line_dash="dot", line_color=C["grey"], annotation_text="alarm", annotation_position="top left")
    fig.update_layout(height=320, yaxis_tickformat=".0%", xaxis_title="departure hour (orange = your flight)", margin=dict(t=10))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    best_h = hours[int(np.argmin(probs))]
    note(f"Lowest risk at {best_h:02d}:00 ({min(probs):.0%}); highest at {hours[int(np.argmax(probs))]:02d}:00 ({max(probs):.0%}).")

with st.expander("Check many flights at once (CSV upload)", icon=":material/upload_file:"):
    st.markdown("Columns: `carrier, origin, dest, date, dep_hhmm, arr_hhmm` (date as YYYY-MM-DD, times like 1730). "
                "A normal day is assumed for dates outside the data.")
    tmpl = pd.DataFrame({"carrier": ["DL", "WN", "AA"], "origin": ["ATL", "MDW", "DFW"], "dest": ["LGA", "DEN", "ORD"],
                         "date": [str(today + dt.timedelta(days=i)) for i in (1, 2, 3)], "dep_hhmm": [1730, 700, 2010], "arr_hhmm": [1945, 815, 2225]})
    st.download_button("Download a template", tmpl.to_csv(index=False).encode(), "template.csv", icon=":material/download:")
    up_file = st.file_uploader("CSV file", type="csv")
    if up_file is not None:
        inp = pd.read_csv(up_file)
        need = {"carrier", "origin", "dest", "date", "dep_hhmm", "arr_hhmm"}
        if not need.issubset(inp.columns):
            st.error(f"Missing columns: {sorted(need - set(inp.columns))}")
        else:
            rows, bad_rows = [], []
            for i, rr in inp.iterrows():
                if rr.origin not in ap.index or rr.dest not in ap.index or rr.carrier not in CARRIER_NAMES:
                    bad_rows.append(i + 1); continue
                rows.append((i, build_feature_row(rr.carrier, rr.origin, rr.dest, rr.date, int(rr.dep_hhmm), int(rr.arr_hhmm))[0]))
            if bad_rows:
                st.warning(f"Skipped row(s) {bad_rows}: unknown airline or airport code.")
            if rows:
                Xb = pd.concat([x for _, x in rows], ignore_index=True)[ALL_FEATURES]
                out = inp.loc[[i for i, _ in rows]].copy()
                out["delay_risk"] = model.predict_proba(Xb)[:, 1]
                out["verdict"] = np.where(out.delay_risk >= thr, "likely delayed", "likely on time")
                st.dataframe(out, column_config={"delay_risk": st.column_config.ProgressColumn("Delay risk", format="percent", min_value=0, max_value=1)},
                             hide_index=True, width="stretch")
                st.download_button("Download results", out.to_csv(index=False).encode(), "predictions.csv", icon=":material/download:")
