import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from ui import C, MODEL_COLORS, header, insight, note, takeaway  # noqa: E402
from utils import MODEL_NAMES, TARGET, facts, load_metadata, load_metric_tables  # noqa: E402

test, val, ci, split, imp, preds = load_metric_tables()
meta = load_metadata()
F = facts()
best = meta["final_model"]
base = test.loc["Baseline (prior)", "PR-AUC"]
r = test.loc[best]
models = test.drop(index="Baseline (prior)")

header("Model performance", f"Four models compared, and the final **{best}** model graded once on **{F['test_rows']:,} unseen flights** "
       f"from the newest months ({F['test_from']} – {F['test_to']}).")
k = st.columns(4)
k[0].metric("Late flights caught", f"{r['TPR (Recall)']:.0%}", help="Of all flights that were really late, the share flagged in advance")
k[1].metric("Alarms that are right", f"{r['Precision']:.0%}", f"{(r['Precision'] - base) * 100:+.0f} pts vs random")
k[2].metric("ROC-AUC (test)", f"{r['ROC-AUC']:.3f}", help="0.5 = guessing, 1.0 = perfect ranking")
k[3].metric("PR-AUC (test)", f"{r['PR-AUC']:.3f}", f"no-skill {base:.3f}", delta_color="off")
note(f"Thresholds were chosen on the validation month ({F['val_from']} – {F['val_to']}); the test months were used only once, "
     "after every choice had been made.")

t1, t2, t3, t4, t5 = st.tabs([":material/leaderboard: Model comparison", ":material/show_chart: Curves",
                              ":material/tune: Alarm threshold", ":material/balance: Where it struggles",
                              ":material/key: What it relies on"])

with t1:
    st.subheader("Comparing the four models")
    i1, i2, i3 = st.columns(3)
    with i1:
        insight("Best on the main metric", best, f"PR-AUC {r['PR-AUC']:.3f}, {r['PR-AUC'] / base:.2f}× the no-skill level")
    with i2:
        lr = test.loc["Logistic Regression"]
        insight("Gain over the linear baseline", f"{lr['PR-AUC']:.3f} → {r['PR-AUC']:.3f}",
                "PR-AUC of logistic regression vs the final model")
    with i3:
        gap = models["ROC-AUC"].max() - models["ROC-AUC"].min()
        insight("Gap between best and worst", f"{gap:.3f} ROC-AUC", "Models are close: framing and features matter more than the algorithm", "warn")
    st.write("")
    metric = st.segmented_control("Compare by", ["PR-AUC", "ROC-AUC", "F1", "Balanced Acc.", "Brier"], default="PR-AUC")
    metric = metric or "PR-AUC"
    cmp_ = test[metric].rename("value").reset_index().rename(columns={"index": "model"})
    fig = px.bar(cmp_, x="value", y="model", color="model", color_discrete_map=MODEL_COLORS, text_auto=".3f", orientation="h",
                 title=f"{metric} on the test set" + (" (lower is better)" if metric == "Brier" else " (higher is better)"))
    lo = cmp_.value.min()
    st.plotly_chart(fig.update_layout(showlegend=False, yaxis_title=None, xaxis_title=None, height=320,
                                      xaxis_range=[max(0, lo - (cmp_.value.max() - lo) * 0.6), cmp_.value.max() * 1.03]), width="stretch")
    cols = ["TPR (Recall)", "TNR (Specificity)", "ROC-AUC", "PR-AUC", "Precision", "F1", "Balanced Acc.", "Brier", "Threshold"]
    st.dataframe(test[cols].style.format("{:.3f}").highlight_max(subset=cols[2:7], color="#CCEFEA")
                 .highlight_min(subset=["Brier"], color="#CCEFEA"), width="stretch")
    a, b = st.columns(2)
    with a:
        st.markdown("**95 % confidence intervals** (resampling whole test days)")
        st.dataframe(ci, width="stretch")
    with b:
        st.markdown("**Honest vs naive testing** (final model)")
        st.dataframe(split.style.format("{:.3f}"), width="stretch")
        note("A random shuffle puts flights from the same storm day in both training and testing, so it reports a better "
             "score than the model would achieve in real use. The date-based split gives the realistic number.")
    with st.expander(f"Why was {best} chosen?", icon=":material/help:"):
        st.markdown(f"""
- **PR-AUC** is the main metric because late flights are the minority ({preds[TARGET].mean():.0%} of test flights). {best} has the highest ({r['PR-AUC']:.3f}).
- It also has the best **ROC-AUC** ({r['ROC-AUC']:.3f}) and the most trustworthy probabilities: Brier score {r['Brier']:.3f} against {test.loc['Baseline (prior)', 'Brier']:.3f} for the baseline.
- The bootstrap intervals of the top models overlap, so the lead is consistent but small.
- Because the app shows probabilities to people, calibration and PR-AUC decided the choice.
""")

with t2:
    y = preds[TARGET].values
    c1, c2 = st.columns(2)
    roc, prc = go.Figure(), go.Figure()
    for m in MODEL_NAMES:
        p = preds[f"p_{m}"].values
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        roc.add_scatter(x=fpr, y=tpr, name=m, line=dict(color=MODEL_COLORS[m], width=2.5 if m == best else 1.5))
        prc.add_scatter(x=rc, y=pr, name=m, line=dict(color=MODEL_COLORS[m], width=2.5 if m == best else 1.5))
    roc.add_scatter(x=[0, 1], y=[0, 1], name="guessing", line=dict(dash="dot", color="#94A3B8"))
    prc.add_hline(y=y.mean(), line_dash="dot", line_color="#94A3B8", annotation_text="guessing")
    roc.update_layout(title="ROC curve: higher and further left is better", xaxis_title="On-time flights wrongly flagged",
                      yaxis_title="Late flights caught", height=420, legend=dict(orientation="h", y=-0.25))
    prc.update_layout(title="Precision–recall: higher is better", xaxis_title="Late flights caught (recall)",
                      yaxis_title="Alarms that are right (precision)", height=420, legend=dict(orientation="h", y=-0.25))
    c1.plotly_chart(roc, width="stretch"); c2.plotly_chart(prc, width="stretch")
    note("Curves use a 100,000-flight random sample of the test months.")

with t3:
    st.subheader("Choose when to raise an alarm")
    note("The model gives a probability. Below the threshold we say 'likely on time', above it 'likely delayed'. A low threshold "
         "catches more delays but raises more false alarms.")
    a, b = st.columns([1, 2])
    m = a.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best))
    t = b.slider("Alarm threshold", 0.05, 0.80, float(meta["thresholds"][m]), 0.01, format="%.2f")
    y = preds[TARGET].values; p = preds[f"p_{m}"].values; pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    x1, x2 = st.columns([1, 1])
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actually on time", "Actually late"], columns=["Predicted on time", "Predicted late"])
    x1.plotly_chart(px.imshow(cm, text_auto=",", color_continuous_scale=["#F0FBF9", C["teal"]], title="Confusion matrix (100,000 test flights)")
                    .update_layout(coloraxis_showscale=False, height=360), width="stretch")
    with x2:
        q = st.columns(2)
        q[0].metric("Flights flagged", f"{pred.mean():.0%}")
        q[1].metric("Late flights caught", f"{tp / (tp + fn):.0%}")
        q = st.columns(2)
        q[0].metric("Alarms that are right", f"{tp / max(tp + fp, 1):.0%}")
        q[1].metric("On-time flights left alone", f"{tn / (tn + fp):.0%}")
        takeaway(f"At {t:.2f}, **{fn:,}** late flights slip through unflagged and **{fp:,}** on-time flights get a false alarm. "
                 "An airline would pick the threshold from the cost of each mistake.")

with t4:
    seg = st.segmented_control("Split by", ["Airline", "Time of day"], default="Airline") or "Airline"
    key = "OP_UNIQUE_CARRIER" if seg == "Airline" else "DEP_TIME_BLOCK"
    rows = [{seg: k_, "ROC-AUC": roc_auc_score(s[TARGET], s[f"p_{best}"]), "flights": len(s), "share late": s[TARGET].mean()}
            for k_, s in preds.groupby(key) if s[TARGET].nunique() > 1]
    sd = pd.DataFrame(rows).sort_values("ROC-AUC")
    st.plotly_chart(px.bar(sd, x=seg, y="ROC-AUC", hover_data={"flights": ":,", "share late": ":.0%"}, range_y=[0.5, 0.82],
                           color_discrete_sequence=[C["teal"]], title=f"Ranking quality by {seg.lower()}")
                    .add_hline(y=r["ROC-AUC"], line_dash="dot", annotation_text="overall").update_layout(height=360), width="stretch")
    daily = preds.groupby("FL_DATE").agg(actual=(TARGET, "mean"), predicted=(f"p_{best}", "mean")).reset_index()
    fig = px.line(daily, x="FL_DATE", y=["actual", "predicted"], markers=True, labels={"value": "share late", "FL_DATE": "", "variable": ""},
                  title="Each test day: actual share late vs the model's average prediction",
                  color_discrete_map={"actual": C["text"], "predicted": C["teal"]})
    st.plotly_chart(fig.update_layout(yaxis_tickformat=".0%", height=360, legend=dict(orientation="h", y=1.1)), width="stretch")
    takeaway("The model follows the ups and downs, but **about one day late**: it only learns about a storm from yesterday's numbers. "
             "Adding weather forecasts is the most obvious next step.")

with t5:
    labels = {"DAYS_TO_HOLIDAY": "Days to nearest public holiday", "DEP_HOUR_SIN": "Departure hour", "NATIONAL_PREV_DAY_RATE": "Yesterday: nationwide disruption",
              "CARRIER_PREV_DAY_RATE": "Yesterday: airline disruption", "ORIGIN_PREV_DAY_RATE": "Yesterday: origin airport disruption",
              "DEST_PREV_DAY_RATE": "Yesterday: destination airport disruption", "DAY_OF_WEEK": "Day of week", "ARR_HOUR_SIN": "Arrival hour",
              "OP_UNIQUE_CARRIER": "Airline", "ORIGIN_LON": "Origin longitude", "DEST_LON": "Destination longitude",
              "DEP_HOUR_COS": "Departure hour (2nd part)", "ROUTE": "Route", "ORIGIN": "Origin airport", "DEST": "Destination airport",
              "ARR_HOUR_COS": "Arrival hour (2nd part)", "LOG_DEST_HOURLY_ARRS": "Arrivals per hour at destination",
              "LOG_ORIGIN_DAILY_DEPS": "Departures per day at origin", "LOG_ORIGIN_HOURLY_DEPS": "Departures per hour at origin"}
    top = imp.head(12)[::-1]
    fig = px.bar(x=top.values, y=[labels.get(i, i) for i in top.index], orientation="h", color_discrete_sequence=[C["teal"]],
                 labels={"x": "Drop in PR-AUC when this input is shuffled", "y": ""}, title=f"What {best} relies on (permutation importance)")
    st.plotly_chart(fig.update_layout(height=460), width="stretch")
    top3 = [labels.get(i, i) for i in imp.head(3).index]
    takeaway(f"The three most important inputs are **{top3[0]}**, **{top3[1]}** and **{top3[2]}**. Departure time captures how delays "
             "build up during the day; yesterday's disruption captures storms that last several days.")
