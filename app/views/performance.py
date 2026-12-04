import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from ui import C, MODEL_COLORS, callout, note, section, strip, takeaway, ticket, title  # noqa: E402
from utils import MODEL_NAMES, TARGET, facts, load_metadata, load_metric_tables  # noqa: E402

test, val, ci, split, imp, preds = load_metric_tables()
meta = load_metadata()
F = facts()
best = meta["final_model"]
base = test.loc["Baseline (prior)", "PR-AUC"]
r = test.loc[best]
models = test.drop(index="Baseline (prior)")

title("GATE D4", "How good is the model?", f"Four models compared, and the final **{best}** model graded once on **{F['test_rows']:,} flights** "
      f"from the newest months ({F['test_from']} – {F['test_to']}) that it had never seen.")
strip([("Late flights caught", f"{r['TPR (Recall)']:.0%}", "recall: warned in advance"),
       ("Alarms that are right", f"{r['Precision']:.0%}", f"precision · {base:.0%} if random"),
       ("ROC-AUC", f"{r['ROC-AUC']:.3f}", "ranking quality · 0.5 = guessing"),
       ("PR-AUC", f"{r['PR-AUC']:.3f}", f"main metric · no-skill {base:.3f}")])
note(f"Alarm thresholds were chosen on the validation month ({F['val_from']} – {F['val_to']}); the test months were used only once.")

view = st.pills("Section", ["Model comparison", "Curves", "Alarm threshold", "Where it struggles", "What it relies on"],
                default="Model comparison", label_visibility="collapsed") or "Model comparison"

if view == "Model comparison":
    c = st.columns(3)
    with c[0]:
        ticket("CHOSEN", best, f"Highest PR-AUC ({r['PR-AUC']:.3f}, {r['PR-AUC'] / base:.2f}× no-skill), but only just ahead of the next two models", tone="g")
    with c[1]:
        lr = test.loc["Logistic Regression"]
        ticket("VS LINEAR BASELINE", f"{lr['PR-AUC']:.3f} → {r['PR-AUC']:.3f}", "PR-AUC of logistic regression vs the final model")
    with c[2]:
        gap = models["ROC-AUC"].round(3).max() - models["ROC-AUC"].round(3).min()
        ticket("SPREAD", f"{gap:.3f} ROC-AUC", "between the best and worst model: features and framing matter more than the algorithm")
    st.write("")
    metric = st.radio("Compare by", ["PR-AUC", "ROC-AUC", "F1", "Balanced Acc.", "Brier"], horizontal=True)
    cmp_ = test[metric].rename("value").reset_index().rename(columns={"index": "model"})
    cmp_ = cmp_.sort_values("value", ascending=metric == "Brier")
    fig = go.Figure(go.Scatter(x=cmp_.value, y=cmp_.model, mode="markers+text", text=[f"{v:.3f}" for v in cmp_.value], textposition="middle right",
                               marker=dict(size=16, color=[MODEL_COLORS[m] for m in cmp_.model], line=dict(color="#111", width=1))))
    for _, rr in cmp_.iterrows():
        fig.add_shape(type="line", x0=cmp_.value.min() * 0.97, x1=rr.value, y0=rr.model, y1=rr.model, line=dict(color="#D1CEC6", width=3))
    fig.update_layout(title=f"{metric} on the test months" + (" (lower is better)" if metric == "Brier" else " (higher is better)"),
                      height=300, xaxis=dict(range=[cmp_.value.min() * 0.95, cmp_.value.max() * 1.06]))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    cols = ["TPR (Recall)", "TNR (Specificity)", "ROC-AUC", "PR-AUC", "Precision", "F1", "Balanced Acc.", "Brier", "Threshold"]
    st.dataframe(test[cols].style.format("{:.3f}").highlight_max(subset=cols[2:7], color="#FFF1C7").highlight_min(subset=["Brier"], color="#FFF1C7"),
                 width="stretch")
    a, b = st.columns(2)
    with a:
        st.markdown("**95 % confidence intervals** (resampling whole test days)")
        st.dataframe(ci, width="stretch")
    with b:
        st.markdown("**Honest vs naive testing** (final model)")
        st.dataframe(split.style.format("{:.3f}"), width="stretch")
        note("A random shuffle puts flights from the same storm day in training and testing, so it overstates the score. The date-based split is realistic.")
    pb = pd.read_csv(Path(__file__).resolve().parents[2] / "models" / "paired_bootstrap.csv")
    section("?", f"Is {best} really better?")
    pr = pb[pb.metric == "PR-AUC"].set_index("comparison")
    sig = [c_.split(" − ")[1] for c_, rr in pr.iterrows() if rr.ci_low > 0]
    ns = [c_.split(" − ")[1] for c_, rr in pr.iterrows() if rr.ci_low <= 0]
    callout(f"The separate confidence intervals above overlap, so we tested the <b>difference</b> directly: a paired bootstrap that resamples "
            f"whole test days and scores both models on the same days. On PR-AUC, {best} is clearly better than <b>{', '.join(sig) or 'none'}</b>, "
            f"but its lead over <b>{' and '.join(ns)}</b> is small and the interval includes zero, so it <b>could be noise</b>. "
            f"It is chosen because it is never worse and has the best-calibrated probabilities, not because it wins decisively.", label="HONEST VERDICT")
    show = pb.assign(**{"95% CI of difference": pb.apply(lambda x: f"[{x.ci_low:+.3f}, {x.ci_high:+.3f}]", axis=1),
                        "resamples where it wins": pb.share_of_resamples_LightGBM_better.map("{:.0%}".format),
                        "verdict": pb.ci_low.map(lambda v: "better" if v > 0 else "not significant")})
    st.dataframe(show[["comparison", "metric", "difference", "95% CI of difference", "resamples where it wins", "verdict"]]
                 .style.format({"difference": "{:+.3f}"}), width="stretch", hide_index=True)
    note("1,000 paired resamples of the 61 test days, on the 100,000-flight test sample.")
    rf = test.loc["Random Forest"]
    callout(f"Random Forest ranks flights well (ROC-AUC {rf['ROC-AUC']:.3f}) but its <b>probabilities are poorly calibrated</b>: its Brier score "
            f"({rf['Brier']:.3f}) is worse than always predicting the average rate ({test.loc['Baseline (prior)', 'Brier']:.3f}). The search picked "
            f"<code>class_weight='balanced_subsample'</code>, which pushes its probabilities towards 50 %; that is why its alarm threshold is "
            f"{rf['Threshold']:.2f} while the others sit near 0.22–0.25. Its ranking is unaffected, but its raw percentages should not be read "
            f"as real chances without calibration (e.g. isotonic regression on the validation month).", label="CAVEAT")
    with st.expander(f"Why {best}?", icon=":material/help:"):
        st.markdown(f"""
- **PR-AUC** is the main metric because late flights are the minority ({preds[TARGET].mean():.0%} of test flights). {best} is highest ({r['PR-AUC']:.3f}).
- It also has the best **ROC-AUC** ({r['ROC-AUC']:.3f}) and the most trustworthy probabilities (Brier {r['Brier']:.3f} vs {test.loc['Baseline (prior)', 'Brier']:.3f} for the baseline).
- The paired bootstrap shows the lead over Logistic Regression and Random Forest on PR-AUC is **not statistically significant**; a simpler model would perform almost as well.
- Random Forest is close on ranking but its probabilities are miscalibrated (Brier worse than the baseline), and the app shows probabilities to users.
""")

elif view == "Curves":
    y = preds[TARGET].values
    c1, c2 = st.columns(2)
    roc, prc = go.Figure(), go.Figure()
    for m in MODEL_NAMES:
        p = preds[f"p_{m}"].values
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        roc.add_scatter(x=fpr, y=tpr, name=m, line=dict(color=MODEL_COLORS[m], width=3 if m == best else 1.5))
        prc.add_scatter(x=rc, y=pr, name=m, line=dict(color=MODEL_COLORS[m], width=3 if m == best else 1.5))
    roc.add_scatter(x=[0, 1], y=[0, 1], name="guessing", line=dict(dash="dot", color="#B9B5AC"))
    prc.add_hline(y=y.mean(), line_dash="dot", line_color="#B9B5AC", annotation_text="guessing")
    roc.update_layout(title="ROC curve", xaxis_title="On-time flights wrongly flagged", yaxis_title="Late flights caught", height=420,
                      legend=dict(orientation="h", y=-0.25))
    prc.update_layout(title="Precision–recall curve", xaxis_title="Late flights caught", yaxis_title="Alarms that are right", height=420,
                      legend=dict(orientation="h", y=-0.25))
    c1.plotly_chart(roc, width="stretch"); c2.plotly_chart(prc, width="stretch")
    note("Higher and further left is better for ROC; higher is better for precision–recall. 100,000-flight sample of the test months.")

elif view == "Alarm threshold":
    a, b = st.columns([1, 2])
    m = a.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best))
    t = b.slider("Raise an alarm when the risk is above", 0.05, 0.80, float(meta["thresholds"][m]), 0.01, format="%.2f")
    y = preds[TARGET].values; p = preds[f"p_{m}"].values; pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    strip([("Flights flagged", f"{pred.mean():.0%}", "of all flights"), ("Late flights caught", f"{tp / (tp + fn):.0%}", "recall"),
           ("Alarms that are right", f"{tp / max(tp + fp, 1):.0%}", "precision"), ("On-time left alone", f"{tn / (tn + fp):.0%}", "specificity")])
    x1, x2 = st.columns([1, 1])
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actually on time", "Actually late"], columns=["Predicted on time", "Predicted late"])
    x1.plotly_chart(px.imshow(cm, text_auto=",", color_continuous_scale=["#FFFDF6", C["yellow"]], title="Confusion matrix (100,000 test flights)")
                    .update_layout(coloraxis_showscale=False, height=360), width="stretch")
    with x2:
        st.write(""); st.write("")
        takeaway(f"At {t:.2f}, **{fn:,}** late flights slip through unflagged and **{fp:,}** on-time flights get a false alarm. "
                 "A lower threshold catches more delays but raises more false alarms; an airline would set it from the cost of each mistake.")

elif view == "Where it struggles":
    seg = st.radio("Split by", ["Airline", "Time of day"], horizontal=True)
    key = "OP_UNIQUE_CARRIER" if seg == "Airline" else "DEP_TIME_BLOCK"
    rows = [{seg: k_, "ROC-AUC": roc_auc_score(s[TARGET], s[f"p_{best}"]), "flights": len(s), "share late": s[TARGET].mean()}
            for k_, s in preds.groupby(key) if s[TARGET].nunique() > 1]
    sd = pd.DataFrame(rows).sort_values("ROC-AUC")
    fig = px.bar(sd, x=seg, y="ROC-AUC", hover_data={"flights": ":,", "share late": ":.0%"}, range_y=[0.5, 0.82],
                 color="ROC-AUC", color_continuous_scale=["#E5484D", "#F5C542", "#1F9D55"], title=f"Ranking quality by {seg.lower()}")
    st.plotly_chart(fig.add_hline(y=r["ROC-AUC"], line_dash="dot", annotation_text="overall").update_layout(height=360, coloraxis_showscale=False), width="stretch")
    daily = preds.groupby("FL_DATE").agg(actual=(TARGET, "mean"), predicted=(f"p_{best}", "mean")).reset_index()
    fig = px.line(daily, x="FL_DATE", y=["actual", "predicted"], markers=True, labels={"value": "share late", "FL_DATE": "", "variable": ""},
                  title="Each test day: actual share late vs the model's average prediction",
                  color_discrete_map={"actual": C["board"], "predicted": C["yellow"]})
    st.plotly_chart(fig.update_layout(yaxis_tickformat=".0%", height=360, legend=dict(orientation="h", y=1.12)), width="stretch")
    takeaway("The model follows the ups and downs, but **about one day late**: it only learns about a storm from yesterday's numbers. "
             "Weather forecasts are the most obvious next step.")

else:
    labels = {"DAYS_TO_HOLIDAY": "Days to nearest public holiday", "DEP_HOUR_SIN": "Departure hour", "NATIONAL_PREV_DAY_RATE": "Yesterday: nationwide disruption",
              "CARRIER_PREV_DAY_RATE": "Yesterday: airline disruption", "ORIGIN_PREV_DAY_RATE": "Yesterday: origin airport disruption",
              "DEST_PREV_DAY_RATE": "Yesterday: destination airport disruption", "DAY_OF_WEEK": "Day of week", "ARR_HOUR_SIN": "Arrival hour",
              "OP_UNIQUE_CARRIER": "Airline", "ORIGIN_LON": "Origin longitude", "DEST_LON": "Destination longitude",
              "DEP_HOUR_COS": "Departure hour (2nd part)", "ROUTE": "Route", "ORIGIN": "Origin airport", "DEST": "Destination airport",
              "ARR_HOUR_COS": "Arrival hour (2nd part)", "LOG_DEST_HOURLY_ARRS": "Arrivals per hour at destination",
              "LOG_ORIGIN_DAILY_DEPS": "Departures per day at origin", "LOG_ORIGIN_HOURLY_DEPS": "Departures per hour at origin"}
    top = imp.head(12)[::-1]
    fig = px.bar(x=top.values, y=[labels.get(i, i) for i in top.index], orientation="h", color_discrete_sequence=[C["board"]],
                 labels={"x": "Drop in PR-AUC when this input is shuffled", "y": ""}, title=f"What {best} relies on (permutation importance)")
    st.plotly_chart(fig.update_layout(height=460), width="stretch")
    top3 = [labels.get(i, i) for i in imp.head(3).index]
    takeaway(f"The three most important inputs are **{top3[0]}**, **{top3[1]}** and **{top3[2]}**. Departure time captures how delays "
             "build up during the day; yesterday's disruption captures storms that last several days.")
