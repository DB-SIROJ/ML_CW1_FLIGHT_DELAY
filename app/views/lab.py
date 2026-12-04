import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.features import LAG_FEATURES  # noqa: E402
from src.modeling import best_f1_threshold, evaluate, make_estimator, make_preprocessor  # noqa: E402
from ui import MODEL_COLORS, header, note, takeaway  # noqa: E402
from utils import HIGH_CARD_CATEGORICAL, LOW_CARD_CATEGORICAL, NUMERIC_FEATURES, TARGET, facts, load_metadata, load_sample  # noqa: E402

F = facts()
header("Model lab", "Choose what information the model sees, pick an algorithm and its settings, then train it and see how it "
       f"scores on the newest flights (**{F['test_from']} – {F['test_to']}**), which it has never seen.")
df = load_sample()
meta = load_metadata()

ABOUT = {
    "Logistic Regression": "Adds up the effect of each input in a straight-line way. Simple, fast and easy to explain.",
    "Decision Tree": "Asks a series of yes/no questions (e.g. 'departs after 5 pm?'). Easy to read, but can memorise noise.",
    "Random Forest": "Many trees, each trained on a random slice of the data, then averaged. More stable than one tree.",
    "LightGBM": "Builds small trees one after another, each correcting the errors of the ones before. This is the family of the final model.",
}
GROUPS = {
    "Time of day, weekday and holidays": ["DEP_HOUR_SIN", "DEP_HOUR_COS", "ARR_HOUR_SIN", "ARR_HOUR_COS", "DAY_OF_WEEK", "IS_WEEKEND", "DAYS_TO_HOLIDAY"],
    "Route length": ["LOG_DISTANCE", "SCHED_DURATION", "OVERNIGHT"],
    "Airport busyness": ["LOG_ORIGIN_HOURLY_DEPS", "LOG_DEST_HOURLY_ARRS", "LOG_ORIGIN_DAILY_DEPS", "CARRIER_DAILY_SHARE"],
    "Airport location and size": ["ORIGIN_LAT", "ORIGIN_LON", "ORIGIN_ELEV", "DEST_LAT", "DEST_LON", "DEST_ELEV", "ORIGIN_IS_LARGE", "DEST_IS_LARGE"],
    "Yesterday's disruption": LAG_FEATURES,
}

a, b = st.columns(2, gap="medium")
with a:
    with st.container(border=True, height=480):
        st.markdown("**1. Data and features**")
        chosen = [g for g in GROUPS if st.toggle(g, value=True, key=f"g_{g}")]
        use_cats = st.toggle("Airline, airports and route", value=True, help="Categories, target-encoded inside the pipeline")
        n_train = st.select_slider("Training flights (random sample of the training months)", [10_000, 25_000, 50_000, 100_000, 150_000], value=50_000)
        note("Always applied, as in the notebook: missing values filled with the median, numbers standardised, airlines one-hot "
             "encoded, airports and routes target-encoded with cross-fitting.")
with b:
    with st.container(border=True, height=480):
        st.markdown("**2. Algorithm and settings**")
        name = st.selectbox("Algorithm", list(ABOUT), index=3)
        note(ABOUT[name])
        tuned = st.toggle("Use the settings found by the search in the notebook", value=True)
        tp = meta["best_params"][name]
        params = {}
        c1, c2 = st.columns(2)
        if name == "Logistic Regression":
            params["C"] = c1.select_slider("C (lower = simpler)", [0.001, 0.01, 0.03, 0.1, 1.0, 10.0],
                                           value=min([0.001, 0.01, 0.03, 0.1, 1.0, 10.0], key=lambda v: abs(v - tp["C"])), disabled=tuned)
            params["class_weight"] = c2.selectbox("Extra weight on late flights", [None, "balanced"],
                                                  index=0 if tp.get("class_weight") is None else 1, disabled=tuned)
        elif name == "Decision Tree":
            params["max_depth"] = c1.slider("Max depth", 2, 25, int(tp["max_depth"]), disabled=tuned)
            params["min_samples_leaf"] = c2.slider("Smallest leaf (flights)", 1, 2000, int(tp["min_samples_leaf"]), disabled=tuned)
        elif name == "Random Forest":
            params["n_estimators"] = c1.slider("Number of trees", 20, 300, int(tp["n_estimators"]), 20, disabled=tuned)
            params["max_depth"] = c2.slider("Max depth", 4, 30, int(tp["max_depth"]), disabled=tuned)
            params["min_samples_leaf"] = c1.slider("Smallest leaf (flights)", 1, 200, int(tp["min_samples_leaf"]), disabled=tuned)
            params["n_jobs"] = 1
        else:
            params["learning_rate"] = c1.slider("Learning rate", 0.01, 0.3, float(round(tp["learning_rate"], 3)), disabled=tuned)
            params["n_estimators"] = c2.slider("Number of trees", 50, 1000, int(tp["n_estimators"]), 10, disabled=tuned)
            params["num_leaves"] = c1.slider("Leaves per tree", 7, 255, int(tp["num_leaves"]), disabled=tuned)
            params["min_child_samples"] = c2.slider("Smallest leaf (flights)", 20, 2000, int(tp["min_child_samples"]), disabled=tuned)
        if tuned:
            params = dict(tp)
            if name == "Random Forest":
                params["n_jobs"] = 1

note(f"The model is trained on a random sample of the training months ({F['train_from']} – {F['train_to']}), the alarm threshold is "
     f"chosen on {F['val_from']} – {F['val_to']}, and it is scored on {F['test_from']} – {F['test_to']}.")
numeric = [f for g in chosen for f in GROUPS[g]]
low = LOW_CARD_CATEGORICAL if use_cats else ["DEP_TIME_BLOCK"]
high = HIGH_CARD_CATEGORICAL if use_cats else []
feats = numeric + low + high
train = df[df.FL_DATE < F["train_end"]].sample(n_train, random_state=0)
val = df[(df.FL_DATE >= F["train_end"]) & (df.FL_DATE < F["val_end"])]
test = df[df.FL_DATE >= F["val_end"]]


@st.cache_resource(show_spinner=False, max_entries=10)
def fit(name, params_t, feats_t, low_t, high_t, n_train):
    pre = make_preprocessor(numeric=[f for f in feats_t if f in NUMERIC_FEATURES], low=list(low_t), high=list(high_t))
    pipe = Pipeline([("pre", pre), ("model", make_estimator(name, **dict(params_t)))])
    t0 = time.time()
    pipe.fit(train[list(feats_t)], train[TARGET])
    return pipe, time.time() - t0


if "runs" not in st.session_state:
    st.session_state.runs = []
if st.button("Train the model", type="primary", icon=":material/play_arrow:"):
    with st.spinner(f"Training {name} on {n_train:,} flights…"):
        pipe, secs = fit(name, tuple(sorted(params.items())), tuple(feats), tuple(low), tuple(high), n_train)
    pv, pt = pipe.predict_proba(val[feats])[:, 1], pipe.predict_proba(test[feats])[:, 1]
    thr = best_f1_threshold(val[TARGET], pv)
    mt = evaluate(test[TARGET], pt, thr)
    st.session_state.runs.append({"#": len(st.session_state.runs) + 1, "Algorithm": name, "Settings": "tuned" if tuned else "custom",
                                  "Inputs": f"{len(chosen)}/5 groups" + (" + categories" if use_cats else ""), "Train rows": n_train,
                                  "Seconds": round(secs, 1), "ROC-AUC": mt["ROC-AUC"], "PR-AUC": mt["PR-AUC"], "Recall": mt["TPR (Recall)"],
                                  "Precision": mt["Precision"], "F1": mt["F1"], "_curve": roc_curve(test[TARGET], pt)[:2]})
    base = test[TARGET].mean()
    m = st.columns(4)
    m[0].metric("ROC-AUC (test)", f"{mt['ROC-AUC']:.3f}", f"{mt['ROC-AUC'] - 0.5:+.3f} vs guessing")
    m[1].metric("PR-AUC (test)", f"{mt['PR-AUC']:.3f}", f"{mt['PR-AUC'] - base:+.3f} vs guessing")
    m[2].metric("Late flights caught", f"{mt['TPR (Recall)']:.0%}")
    m[3].metric("Alarms that are right", f"{mt['Precision']:.0%}")
    takeaway(f"Trained in {secs:.1f} s. Out of every 100 late flights this model flags **{mt['TPR (Recall)'] * 100:.0f}**; when it raises "
             f"an alarm it is right **{mt['Precision']:.0%}** of the time, against {base:.0%} for random alarms.")
else:
    st.markdown('<div class="plain" style="color:#94A3B8">Choose the data and the algorithm above, then press <b>Train the model</b>. '
                'Each run is added to a leaderboard so you can compare.</div>', unsafe_allow_html=True)

if st.session_state.runs:
    st.subheader("Your runs")
    lb = pd.DataFrame(st.session_state.runs).drop(columns="_curve").sort_values("PR-AUC", ascending=False)
    st.dataframe(lb, column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1"]},
                 hide_index=True, width="stretch")
    fig = go.Figure()
    for rr in st.session_state.runs[-6:]:
        fig.add_scatter(x=rr["_curve"][0], y=rr["_curve"][1], name=f"#{rr['#']} {rr['Algorithm']} ({rr['ROC-AUC']:.3f})",
                        line=dict(color=MODEL_COLORS[rr["Algorithm"]]))
    fig.add_scatter(x=[0, 1], y=[0, 1], name="guessing", line=dict(dash="dot", color="#94A3B8"))
    fig.update_layout(title="ROC curves of your last runs", xaxis_title="On-time flights wrongly flagged",
                      yaxis_title="Late flights caught", height=400)
    st.plotly_chart(fig, width="stretch")
    if st.button("Clear runs", icon=":material/delete:"):
        st.session_state.runs = []
        st.rerun()
    note(f"The notebook trained the final models on millions of flights, so its scores (Model performance) are higher.")
