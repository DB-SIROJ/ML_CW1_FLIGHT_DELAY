import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from ui import C, feature, hero, step, takeaway  # noqa: E402
from utils import TARGET, facts, load_airports, load_metadata, load_metric_tables, load_routes, load_sample  # noqa: E402

df = load_sample()
F = facts()
meta = load_metadata()
test, *_ = load_metric_tables()
best = meta["final_model"]
r = test.loc[best]


@st.cache_data
def route_map():
    ap = load_airports().set_index("IATA")
    routes = load_routes().nlargest(60, "FLIGHTS")
    rate = df.groupby(["ORIGIN", "DEST"])[TARGET].mean()
    fig = go.Figure()
    for _, rr in routes.iterrows():
        if rr.ORIGIN not in ap.index or rr.DEST not in ap.index:
            continue
        o, d = ap.loc[rr.ORIGIN], ap.loc[rr.DEST]
        v = rate.get((rr.ORIGIN, rr.DEST), 0.2)
        col = "#6EE7D7" if v < 0.2 else ("#FBBF24" if v < 0.27 else "#F87171")
        fig.add_trace(go.Scattergeo(lon=[o.LON, d.LON], lat=[o.LAT, d.LAT], mode="lines",
                                    line=dict(width=1.2, color=col), opacity=.75, hoverinfo="skip"))
    hubs = ap.loc[ap.index.intersection(df.ORIGIN.value_counts().head(25).index)]
    fig.add_trace(go.Scattergeo(lon=hubs.LON, lat=hubs.LAT, text=hubs.index, mode="markers+text", textposition="top center",
                                textfont=dict(color="#C9DCE5", size=9), marker=dict(size=5, color="white"), hoverinfo="text"))
    fig.update_geos(scope="usa", bgcolor="rgba(0,0,0,0)", landcolor="#16404F", lakecolor="#0B1F2A", subunitcolor="#1E5566",
                    showlakes=True, showsubunits=True)
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, paper_bgcolor="rgba(0,0,0,0)")
    return fig


left, right = st.columns([1.15, 1], vertical_alignment="center")
with left:
    hero("Machine Learning and Data Analytics coursework · Student 00017497",
         "Will my flight arrive late?",
         f"**{F['n_flights'] / 1e6:.1f} million** U.S. domestic flights from twelve months of government records, explored and "
         f"modelled to estimate, before take-off, the chance that a flight arrives **15 minutes or more late**. The final model "
         f"warns about **{r['TPR (Recall)']:.0%}** of late flights in advance.")
    st.write("")
    b1, b2 = st.columns(2)
    with b1.container(key="cta"):
        st.page_link("views/checker.py", label="Check a flight", icon=":material/flight_takeoff:", use_container_width=True)
    with b2.container(key="cta2"):
        st.page_link("views/dashboard.py", label="Explore the delays", icon=":material/monitoring:", use_container_width=True)
with right:
    with st.container(key="mapcard"):
        st.plotly_chart(route_map(), width="stretch", config={"displayModeBar": False})
        st.markdown('<div style="font-size:.74rem;color:#8FB0C0;text-align:center;margin-top:-.5rem">60 busiest routes · '
                    '<span style="color:#6EE7D7">teal</span> = usually on time, <span style="color:#FBBF24">amber</span> = often late, '
                    '<span style="color:#F87171">red</span> = late more than 27 % of the time</div>', unsafe_allow_html=True)

st.write("")
k = st.columns(4)
k[0].metric("Flights analysed", f"{F['n_flights']:,}", help="Flights that actually operated, after cleaning")
k[1].metric("Arrive 15+ min late", f"{df[TARGET].mean():.1%}", help="Roughly one flight in four or five")
k[2].metric("ROC-AUC (ranking)", f"{r['ROC-AUC']:.2f}", help="0.5 = guessing, 1.0 = perfect. Measured on the newest, unseen months")
k[3].metric("Alarms that are right", f"{r['Precision']:.0%}", f"vs {test.loc['Baseline (prior)', 'PR-AUC']:.0%} if random",
            help="Precision of the final model on the test months")

st.subheader("What you can do here")
cards = [
    ("📊", "Delay dashboard", "Filter by airline, airport, month and hour to see when and where flights run late.", "views/dashboard.py"),
    ("🛫", "Delay checker", "Describe a flight and get its delay risk, the reasons behind it and what would lower it.", "views/checker.py"),
    ("📈", "Model performance", "How the four models compare on unseen flights, where they struggle and what drives them.", "views/performance.py"),
    ("🧪", "Model lab", "Choose the data, an algorithm and its settings, train it live and compare your runs.", "views/lab.py"),
]
cols = st.columns(4)
for c, (ic, t, x, link) in zip(cols, cards):
    with c:
        feature(ic, t, x)
        st.page_link(link, label="Open", icon=":material/arrow_forward:")

st.subheader("How the model was built")
a, b = st.columns(2)
with a:
    step(1, "Data", f"Twelve monthly files from the U.S. Bureau of Transportation Statistics, one for each calendar month "
         f"({F['period']}): {F['n_raw']:,} flights, joined with an airport database.")
    step(2, "Preparation", "Duplicates and a mismatched airport code fixed; cancelled and diverted flights set aside; new features "
         "for time of day, holidays, airport busyness and yesterday's disruption.")
with b:
    step(3, "Models", "Logistic Regression, a Decision Tree, a Random Forest and LightGBM, each tuned with a randomised search "
         "on a separate validation month.")
    step(4, "Honest test", f"Trained on {F['train_from']} – {F['train_to']}, graded once on the newest "
         f"{F['test_rows']:,} flights ({F['test_from']} – {F['test_to']}). Final model: **{best}**.")

h = df.groupby("DEP_HOUR")[TARGET].mean()
takeaway(f"**The biggest single pattern:** flights leaving 17:00–20:59 arrive late {h.loc[17:20].mean():.0%} of the time, "
         f"about {h.loc[17:20].mean() / h.loc[5:6].mean():.1f}× more often than first-wave flights at 05:00–06:59 "
         f"({h.loc[5:6].mean():.0%}). Delays snowball through the day.")
