import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from ui import C, note, risk_colour, section, takeaway, title  # noqa: E402
from utils import (ALL_FEATURES, CARRIER_NAMES, CONDITION_LEVELS, TARGET, airport_label, build_feature_row,  # noqa: E402
                   condition_rates, facts, load_airports, load_metadata, load_model, load_routes, load_sample,
                   prev_day_rates)

title("GATE B2", "Check a flight", "Search for a flight the way you would on a booking site. The model estimates the chance it "
      "lands **15 minutes or more late**, shows why, and what would lower the risk. Results update instantly.")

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


def predict(X):
    return float(model.predict_proba(X)[:, 1][0])


def contributions(X):
    pre, est = model.named_steps["pre"], model.named_steps["model"]
    if not hasattr(est, "booster_"):
        return pd.Series(dtype=float)
    contrib = est.predict(pre.transform(X), pred_contrib=True)[0][:-1]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    out = {}
    for n, v in zip(names, contrib):
        g = next((g for g, keys in GROUP_OF.items() if any(k in n for k in keys)), "Other")
        out[g] = out.get(g, 0.0) + float(v)
    return pd.Series(out).sort_values()


hhmm = lambda t: t.hour * 100 + t.minute  # noqa: E731

# ------------------------------------------------------------------ search bar
with st.container(border=True):
    c = st.columns([1.2, 1.6, 1.6])
    c += st.columns([1.2, 1, 1, 0.6])[:3]
    carriers = list(CARRIER_NAMES)
    a0 = qp.get("airline", "DL")
    carrier = c[0].selectbox("Airline", carriers, index=carriers.index(a0) if a0 in carriers else 0, format_func=lambda k: f"{CARRIER_NAMES[k]}")
    origins = sorted(routes.ORIGIN.unique())
    o0 = qp.get("from", "ATL")
    origin = c[1].selectbox("From", origins, index=origins.index(o0) if o0 in origins else 0, format_func=airport_label)
    dests = sorted(routes.loc[routes.ORIGIN == origin, "DEST"].unique())
    d0 = qp.get("to", "LGA")
    dest = c[2].selectbox("To", dests, index=dests.index(d0) if d0 in dests else 0, format_func=airport_label)
    try:
        date0 = dt.date.fromisoformat(qp.get("date", ""))
    except ValueError:
        date0 = today + dt.timedelta(days=1)
    date = c[3].date_input("Date", date0, min_value=dt.date(2025, 1, 2), max_value=today + dt.timedelta(days=365))
    dep = c[4].time_input("Departs", dt.time.fromisoformat(qp.get("dep", "17:30")), step=300)
    dist0 = float(routes.set_index(["ORIGIN", "DEST"]).DISTANCE.get((origin, dest), 800))
    arr_default = (dt.datetime.combine(date, dep) + dt.timedelta(minutes=int(dist0 / 8 + 30))).time()
    arr = c[5].time_input("Arrives", dt.time.fromisoformat(qp["arr"]) if "arr" in qp else arr_default, step=300)

    prev, is_actual = prev_day_rates(origin, dest, carrier, date)
    yday = pd.Timestamp(date) - pd.Timedelta(days=1)
    cond = None
    if is_actual:
        st.markdown(f"<span class='note'>Day before the flight ({yday:%d %b %Y}) is in the data, so its real disruption levels are used: "
                    f"{origin} {prev['origin']:.0%} · {dest} {prev['dest']:.0%} · airline {prev['carrier']:.0%} · all U.S. {prev['national']:.0%}.</span>",
                    unsafe_allow_html=True)
    else:
        cc = [st.container(), st.container()]
        c0 = qp.get("cond", "⛅ Normal")
        cond = cc[0].pills("Conditions the day before", list(CONDITION_LEVELS), default=c0 if c0 in CONDITION_LEVELS else "⛅ Normal",
                           help="Not in the data for this date: pick what the news or your airline says. Each option uses that airport's own history.")
        prev = condition_rates(origin, dest, carrier, cond or "⛅ Normal")
        cc[1].markdown(f"<div class='note'>Assumed share of disrupted flights the day before: {origin} {prev['origin']:.0%} · "
                       f"{dest} {prev['dest']:.0%} · airline {prev['carrier']:.0%} · all U.S. {prev['national']:.0%}</div>", unsafe_allow_html=True)
st.query_params.from_dict({"airline": carrier, "from": origin, "to": dest, "date": str(date), "dep": f"{dep:%H:%M}",
                           "arr": f"{arr:%H:%M}", **({"cond": cond} if cond else {})})

X, dist = build_feature_row(carrier, origin, dest, date, hhmm(dep), hhmm(arr), *prev.values())
p = predict(X)
col = risk_colour(p, thr)
label = "HIGH RISK" if col == C["red"] else ("ELEVATED" if col == C["amber"] else "LOW RISK")
route_hist = sample[(sample.ORIGIN == origin) & (sample.DEST == dest)]
route_rate = route_hist[TARGET].mean() if len(route_hist) >= 30 else np.nan

# ------------------------------------------------------------------ result
r1, r2 = st.columns([2.1, 1], gap="medium")
with r1:
    o, d_ = ap.loc[origin], ap.loc[dest]
    st.markdown(f"""
<div class="result">
  <div class="row1">
    <div><div class="lbl">Flight</div><div class="val">{carrier} · {pd.Timestamp(date):%a %d %b}</div></div>
    <div><div class="lbl">Route</div><div class="val">{origin} → {dest}</div></div>
    <div><div class="lbl">Time</div><div class="val">{dep:%H:%M} – {arr:%H:%M}</div></div>
    <div><div class="lbl">Distance</div><div class="val">{dist:,.0f} mi</div></div>
  </div>
  <div style="height:1rem"></div>
  <div class="row1">
    <div><div class="lbl">Chance of landing 15+ min late</div><div class="pct">{p:.0%}</div></div>
    <div><span class="pillstat" style="background:{col};color:#111">{label}</span></div>
    <div><div class="lbl">vs average flight</div><div class="val">{p / base_rate:.1f}×</div></div>
    <div><div class="lbl">This route, historically</div><div class="val">{"—" if np.isnan(route_rate) else f"{route_rate:.0%} late"}</div></div>
  </div>
  <div class="msg">{o.AIRPORT_NAME} → {d_.AIRPORT_NAME} with {CARRIER_NAMES[carrier]}. The model raises an alarm above {thr:.0%},
  so this flight is <b style="color:{col}">{"flagged as a delay risk" if p >= thr else "not flagged"}</b>: a {p:.0%} risk still means
  it lands on time about {1 - p:.0%} of the time{" (higher risk than usual)" if p > base_rate * 1.1 else ""}.</div>
</div>""", unsafe_allow_html=True)
with r2:
    g = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"family": "JetBrains Mono", "size": 40}},
                               gauge={"axis": {"range": [0, 60], "ticksuffix": "%"}, "bar": {"color": C["board"], "thickness": 0.25},
                                      "steps": [{"range": [0, thr * 100], "color": "#DDF3E6"},
                                                {"range": [thr * 100, max(thr * 1.6, .4) * 100], "color": "#FFE7B3"},
                                                {"range": [max(thr * 1.6, .4) * 100, 60], "color": "#FDE2E3"}],
                                      "threshold": {"line": {"color": C["red"], "width": 3}, "value": thr * 100}}))
    g.update_layout(height=240, margin=dict(t=25, b=10, l=45, r=45))
    st.plotly_chart(g, width="stretch", config={"displayModeBar": False})
    note(f"Green: below the alarm ({thr:.0%}). Amber: elevated. Red: high." + ("" if is_actual else f" New dates assume the patterns of {F['period']} still hold."))
note("🔗 The page address follows your search, so you can copy it to share this exact estimate.")

# ------------------------------------------------------------------ scenarios
dur = (arr.hour * 60 + arr.minute) - (dep.hour * 60 + dep.minute)


def shifted(h):
    am = (h * 60 + dep.minute + dur) % 1440
    return h * 100 + dep.minute, (am // 60) * 100 + am % 60


scen = [("Your flight", p)]
d7, a7 = shifted(7); scen.append(("Depart around 07:00", predict(build_feature_row(carrier, origin, dest, date, d7, a7, *prev.values())[0])))
if dep.hour >= 9:
    d3, a3 = shifted(dep.hour - 3); scen.append(("Depart 3 hours earlier", predict(build_feature_row(carrier, origin, dest, date, d3, a3, *prev.values())[0])))
scen.append(("After a calm day", predict(build_feature_row(carrier, origin, dest, date, hhmm(dep), hhmm(arr), *condition_rates(origin, dest, carrier, "🌤️ Calm").values())[0])))
scen.append(("After a storm day", predict(build_feature_row(carrier, origin, dest, date, hhmm(dep), hhmm(arr), *condition_rates(origin, dest, carrier, "⛈️ Severe").values())[0])))
alts = [k for k in route_hist.OP_UNIQUE_CARRIER.value_counts().index if k != carrier and k in CARRIER_NAMES][:5]
if alts:
    alt_p = {k: predict(build_feature_row(k, origin, dest, date, hhmm(dep), hhmm(arr), *prev.values())[0]) for k in alts}
    ba = min(alt_p, key=alt_p.get)
    if alt_p[ba] < p - .01:  # only suggest an airline that lowers the risk by at least 1 point
        scen.append((f"Fly {CARRIER_NAMES[ba]} instead", alt_p[ba]))

s1, s2 = st.columns(2, gap="large")
with s1:
    section("A", "What would change the risk?")
    sd = pd.DataFrame(scen, columns=["scenario", "risk"])[::-1]
    fig = go.Figure(go.Bar(x=sd.risk, y=sd.scenario, orientation="h", text=[f"{v:.0%}" for v in sd.risk], textposition="outside",
                           marker_color=[C["board"] if s == "Your flight" else (C["green"] if v < p - .01 else (C["red"] if v > p + .01 else "#B9B5AC"))
                                         for s, v in zip(sd.scenario, sd.risk)]))
    fig.add_vline(x=thr, line_dash="dot", line_color=C["red"], annotation_text="alarm", annotation_position="top")
    fig.update_layout(height=300, xaxis_tickformat=".0%", xaxis_range=[0, max(sd.risk.max() * 1.25, thr * 1.3)], margin=dict(t=20))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    note("Each bar changes one thing and asks the model again (green = lower than your flight, red = higher). "
         "It shows how the model behaves, not a guarantee.")
with s2:
    section("B", "Why this risk?")
    gr = contributions(X)
    if len(gr):
        fig = go.Figure(go.Bar(x=gr.values, y=gr.index, orientation="h",
                               marker_color=[C["red"] if v > 0 else C["green"] for v in gr.values],
                               text=["raises" if v > 0 else "lowers" for v in gr.values], textposition="outside"))
        fig.add_vline(x=0, line_color="#9E9A91")
        span = max(abs(gr.values)) * 1.45
        fig.update_layout(height=300, xaxis=dict(range=[-span, span], title="← lowers risk · raises risk →", showticklabels=False), margin=dict(t=20))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        up = gr[gr > 0]
        note("SHAP values from the LightGBM model: how much each group of factors moves this flight away from an average flight.")
        if len(up):
            takeaway(f"The strongest factor raising the risk is **{up.idxmax().lower()}**.")

section("C", "Same flight, other departure times")
hours = list(range(5, 24))
probs = [predict(build_feature_row(carrier, origin, dest, date, *shifted(h), *prev.values())[0]) for h in hours]
fig = go.Figure()
fig.add_trace(go.Scatter(x=hours, y=probs, mode="lines+markers", line=dict(color=C["board"], width=2.5), fill="tozeroy",
                         fillcolor="rgba(255,184,0,.18)", hovertemplate="%{x}:00 → %{y:.0%}<extra></extra>", name="risk"))
fig.add_trace(go.Scatter(x=[dep.hour], y=[p], mode="markers", marker=dict(size=14, color=C["yellow"], line=dict(color=C["board"], width=2)),
                         name="your flight", hovertemplate="your flight: %{y:.0%}<extra></extra>"))
fig.add_trace(go.Scatter(x=[hours[0] - .5, hours[-1] + .5], y=[thr, thr], mode="lines+text", line=dict(color=C["red"], dash="dot", width=2),
                         text=[f"alarm {thr:.0%}", ""], textposition="top right", textfont=dict(color=C["red"]), hoverinfo="skip"))
fig.update_layout(height=320, yaxis=dict(tickformat=".0%", range=[0, max(max(probs), thr) * 1.25]),
                  xaxis=dict(title="departure hour", tickmode="array", tickvals=hours, ticktext=[f"{h:02d}" for h in hours],
                             range=[hours[0] - .6, hours[-1] + .6]), showlegend=False, margin=dict(t=20, r=20))
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
note(f"Lowest risk at {hours[int(np.argmin(probs))]:02d}:00 ({min(probs):.0%}); highest at {hours[int(np.argmax(probs))]:02d}:00 ({max(probs):.0%}).")

with st.expander("Check many flights at once (CSV upload)", icon=":material/upload_file:"):
    st.markdown("Columns: `carrier, origin, dest, date, dep_hhmm, arr_hhmm` (date YYYY-MM-DD, times like 1730). A normal day is assumed for new dates.")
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
            rows, bad = [], []
            for i, rr in inp.iterrows():
                if rr.origin not in ap.index or rr.dest not in ap.index or rr.carrier not in CARRIER_NAMES:
                    bad.append(i + 1); continue
                rows.append((i, build_feature_row(rr.carrier, rr.origin, rr.dest, rr.date, int(rr.dep_hhmm), int(rr.arr_hhmm))[0]))
            if bad:
                st.warning(f"Skipped row(s) {bad}: unknown airline or airport code.")
            if rows:
                Xb = pd.concat([x for _, x in rows], ignore_index=True)[ALL_FEATURES]
                out = inp.loc[[i for i, _ in rows]].copy()
                out["delay_risk"] = model.predict_proba(Xb)[:, 1]
                out["verdict"] = np.where(out.delay_risk >= thr, "delay risk", "low risk")
                st.dataframe(out, column_config={"delay_risk": st.column_config.ProgressColumn("Delay risk", format="percent", min_value=0, max_value=1)},
                             hide_index=True, width="stretch")
                st.download_button("Download results", out.to_csv(index=False).encode(), "predictions.csv", icon=":material/download:")
