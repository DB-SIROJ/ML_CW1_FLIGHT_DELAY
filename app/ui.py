"""Design system of the app: palette, typography, CSS and reusable components.

Visual language: deep-teal sidebar, white content cards with a hairline border, one accent colour
(teal) for interface elements and one signal colour (amber -> red) reserved for delay risk.
"""
import re

import plotly.express as px
import plotly.io as pio
import streamlit as st

C = {
    "ink": "#0B1F2A", "ink2": "#123447", "teal": "#0E9384", "teal_l": "#CCEFEA", "amber": "#F59E0B",
    "red": "#DC4C3E", "green": "#16A34A", "grey": "#64748B", "line": "#E2E8F0", "bg": "#F7F9FB", "text": "#0F172A",
}
MODEL_COLORS = {"Logistic Regression": "#3B82F6", "Decision Tree": "#F59E0B", "Random Forest": "#10B981",
                "LightGBM": "#0E9384", "Baseline (prior)": "#94A3B8"}
RISK_SCALE = ["#D1FAE5", "#FDE68A", "#F59E0B", "#DC4C3E"]

pio.templates["flight"] = pio.templates["plotly_white"]
pio.templates["flight"].layout.update(
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=C["text"]),
    colorway=[C["teal"], C["amber"], "#3B82F6", "#10B981", C["red"], C["grey"]],
    title=dict(font=dict(size=15), x=0, xanchor="left"), margin=dict(t=48, l=8, r=8, b=8),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#EEF2F6", zerolinecolor="#E2E8F0"), yaxis=dict(gridcolor="#EEF2F6", zerolinecolor="#E2E8F0"),
)
pio.templates.default = "flight"
px.defaults.template = "flight"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, p, li, td, th, label, h1, h2, h3, h4, h5, h6, input, textarea,
div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"], div[data-testid="stMarkdownContainer"] {{font-family: 'Inter', 'Segoe UI', sans-serif;}}
span[data-testid="stIconMaterial"] {{font-family: 'Material Symbols Rounded' !important;}}
.stApp {{background: {C['bg']};}}
.block-container {{padding-top: 3.2rem; max-width: 1180px;}}
header[data-testid="stHeader"] {{background: rgba(247,249,251,.85); backdrop-filter: blur(6px);}}
[data-testid="stSidebarHeader"] img, [data-testid="stLogo"] {{height: 2.6rem !important; max-width: 100%;}}
.st-key-cta a {{background: {C['teal']}; border-radius: 10px; padding: .55rem .9rem; justify-content: center;}}
.st-key-cta a span, .st-key-cta a p {{color: white !important; font-weight: 600;}}
.st-key-cta2 a {{background: white; border: 1px solid {C['line']}; border-radius: 10px; padding: .55rem .9rem; justify-content: center;}}
.st-key-cta2 a p {{font-weight: 600;}}
h1 {{font-weight: 800; letter-spacing: -0.025em; color: {C['text']};}}
h2, h3 {{font-weight: 700; letter-spacing: -0.015em; color: {C['text']};}}

/* sidebar */
section[data-testid="stSidebar"] {{background: {C['ink']};}}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div {{color: #D7E3EA;}}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {{border-radius: 8px; margin: 1px 0;}}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {{background: rgba(255,255,255,.06);}}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {{background: rgba(14,147,132,.30);}}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] span {{color: #FFFFFF; font-weight: 600;}}
section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] span,
section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {{color: #7FA3B5 !important; font-size: .76rem;
  text-transform: uppercase; letter-spacing: .07em;}}
section[data-testid="stSidebar"] hr {{border-color: rgba(255,255,255,.1);}}
.brand {{display:flex; align-items:center; gap:.65rem; padding:.1rem 0 .4rem 0;}}
.brand .logo {{background: {C['teal']}; width:2.2rem; height:2.2rem; border-radius:9px; display:flex;
               align-items:center; justify-content:center; font-size:1.15rem; color: white !important;}}
.brand .name {{font-weight:700; color:#FFFFFF !important; line-height:1.15; font-size: .98rem;}}
.brand .sub {{font-size:.72rem; color:#8FB0C0 !important;}}
.side-info b {{display:block; color:#FFFFFF !important; font-size:.78rem; margin-top:.6rem;}}
.side-info span {{font-size:.76rem; color:#9DB7C5 !important;}}

/* page header */
.eyebrow {{color: {C['teal']}; font-weight: 700; font-size: .74rem; letter-spacing: .1em; text-transform: uppercase; margin-bottom: .1rem;}}
.lede {{color: #475569; font-size: 1.04rem; margin: -.4rem 0 1.2rem 0; max-width: 840px;}}

/* cards */
div[data-testid="stMetric"] {{background: white; border: 1px solid {C['line']}; border-radius: 12px; padding: .85rem 1rem;}}
div[data-testid="stMetricLabel"] p {{color: #475569; font-weight: 500;}}
div[data-testid="stMetricValue"] {{font-weight: 700; letter-spacing: -0.02em;}}
div[data-testid="stVerticalBlockBorderWrapper"] {{background: white; border-radius: 14px;}}
.insight {{background: white; border: 1px solid {C['line']}; border-left: 4px solid {C['teal']}; border-radius: 10px;
           padding: .8rem 1rem; height: 100%;}}
.insight .k {{font-size: .7rem; font-weight: 700; letter-spacing: .08em; color: #64748B; text-transform: uppercase;}}
.insight .v {{font-size: 1.35rem; font-weight: 800; color: {C['text']}; letter-spacing: -0.02em; margin: .15rem 0;}}
.insight .d {{font-size: .86rem; color: #475569;}}
.insight.warn {{border-left-color: {C['amber']};}}
.insight.bad {{border-left-color: {C['red']};}}
.feature {{background: white; border: 1px solid {C['line']}; border-radius: 14px; padding: 1.1rem 1.15rem; height: 100%;}}
.feature .ic {{width: 2.2rem; height: 2.2rem; border-radius: 9px; background: {C['teal_l']}; display:flex; align-items:center;
               justify-content:center; font-size: 1.1rem; margin-bottom: .55rem;}}
.feature h4 {{margin: 0 0 .25rem 0; font-size: 1.02rem;}}
.feature p {{margin: 0; color: #475569; font-size: .9rem;}}
.note {{color: #64748B; font-size: .86rem; margin-top: .2rem;}}
.takeaway {{background: #F0FBF9; border: 1px solid #C7EDE7; border-radius: 10px; padding: .65rem .9rem; margin: .1rem 0 1rem 0;
            color: #134E4A; font-size: .93rem;}}
.plain {{background: white; border: 1px solid {C['line']}; border-radius: 12px; padding: .9rem 1.1rem; margin: .2rem 0 1rem 0; color: #334155;}}
.plain b.t {{display:block; font-size:.7rem; text-transform: uppercase; letter-spacing:.08em; color:{C['teal']}; margin-bottom:.3rem;}}

/* hero */
.hero {{background: radial-gradient(1200px 420px at 85% 0%, #145A63 0%, {C['ink2']} 45%, {C['ink']} 100%); color: white;
        padding: 2rem 2.1rem; border-radius: 18px; height: 100%;}}
.hero .eyebrow {{color: #6EE7D7;}}
.hero h1 {{color: white; font-size: 2.3rem; line-height: 1.12; margin: .25rem 0 .7rem 0; padding: 0;}}
.hero p {{color: #C9DCE5; font-size: 1.02rem; margin: 0;}}
.hero b {{color: white;}}

/* boarding-pass result card */
.pass {{background: linear-gradient(160deg, {C['ink2']} 0%, {C['ink']} 100%); color: white; border-radius: 18px; padding: 1.25rem 1.35rem;}}
.pass .k {{font-size: .7rem; letter-spacing: .1em; text-transform: uppercase; color: #8FB0C0;}}
.pass .big {{font-size: 3.1rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.05; margin: .15rem 0;}}
.pass .route {{display:flex; justify-content:space-between; align-items:flex-end; border-bottom: 1px dashed rgba(255,255,255,.25);
               padding-bottom: .7rem; margin-bottom: .8rem;}}
.pass .code {{font-size: 1.7rem; font-weight: 800; letter-spacing: .02em; color: white;}}
.pass .city {{font-size: .72rem; color: #9DB7C5; max-width: 9rem;}}
.pass .plane {{color: #6EE7D7; font-size: .8rem; text-align:center;}}
.pass .chip {{display:inline-block; padding: .2rem .65rem; border-radius: 999px; font-size: .78rem; font-weight: 700;}}
.pass .row {{display:flex; justify-content:space-between; gap: 1rem; font-size: .85rem; padding: .38rem 0; border-top: 1px solid rgba(255,255,255,.08);}}
.pass .row span:first-child {{color: #9DB7C5;}}
.pass .row span:last-child {{color: white; font-weight: 600; text-align: right;}}
.meter {{position: relative; height: 8px; border-radius: 999px; background: linear-gradient(90deg, #10B981, #FBBF24 45%, #DC4C3E);
         margin: .9rem 0 .3rem 0;}}
.meter .dot {{position:absolute; top:-5px; width: 4px; height: 18px; background: white; border-radius: 2px; box-shadow: 0 0 0 2px rgba(11,31,42,.6);}}
.meter .thr {{position:absolute; top:-3px; width: 2px; height: 14px; background: rgba(255,255,255,.6);}}
.scale {{display:flex; justify-content:space-between; font-size:.7rem; color:#8FB0C0;}}
.whatif {{background: white; border: 1px solid {C['line']}; border-radius: 12px; padding: .75rem .9rem; height: 100%;}}
.whatif .k {{font-size: .68rem; font-weight: 700; letter-spacing: .08em; color: #64748B; text-transform: uppercase;}}
.whatif .v {{font-size: 1.45rem; font-weight: 800; letter-spacing: -0.02em; margin: .1rem 0; color: {C['text']};}}
.whatif .up {{color: {C['red']}; font-weight: 700; font-size: .84rem;}}
.whatif .down {{color: {C['green']}; font-weight: 700; font-size: .84rem;}}
.whatif .same {{color: #64748B; font-weight: 700; font-size: .84rem;}}
.whatif .d {{color: #64748B; font-size: .8rem;}}
.driver {{display:grid; grid-template-columns: 11rem 1fr 4.2rem; align-items:center; gap:.6rem; padding:.42rem 0;
          border-bottom: 1px solid #F1F5F9; font-size:.9rem; color: {C['text']};}}
.driver .track {{position: relative; height: 10px; background: #F1F5F9; border-radius: 5px;}}
.driver .bar {{position:absolute; top:0; height: 10px; border-radius: 5px;}}
.driver .mid {{position:absolute; left:50%; top:-3px; width:1px; height:16px; background:#CBD5E1;}}
.driver .val {{font-size:.8rem; font-weight:700; text-align:right;}}
.step {{display:flex; gap:.8rem; align-items:flex-start; margin:.55rem 0;}}
.step .n {{background:{C['teal']}; color:white; min-width:1.8rem; height:1.8rem; border-radius:50%; display:flex;
           align-items:center; justify-content:center; font-weight:700; font-size:.9rem;}}
.step .s b {{display:block; color:{C['text']};}}
.step .s span {{color:#475569; font-size:.92rem;}}
.footer {{margin-top: 2.5rem; padding-top: .9rem; border-top: 1px solid {C['line']}; color: #64748B; font-size: .8rem;
          display:flex; justify-content:space-between; flex-wrap:wrap; gap:.5rem;}}
div[data-testid="stTabs"] button[role="tab"] p {{font-weight:600;}}
.st-key-mapcard {{background: radial-gradient(900px 300px at 70% 0%, #145A63 0%, #123447 50%, #0B1F2A 100%); border-radius: 18px; padding: .8rem 1rem 1rem 1rem;}}
</style>
"""


def _md(text: str) -> str:
    """Tiny markdown -> HTML for text inside custom HTML blocks (**bold**, *italic*)."""
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, lede: str = "", eyebrow: str = "U.S. flight delays · 2025–2026"):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title, anchor=False)
    if lede:
        st.markdown(f'<div class="lede">{_md(lede)}</div>', unsafe_allow_html=True)


def hero(eyebrow: str, title: str, text: str):
    st.markdown(f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{_md(text)}</p></div>',
                unsafe_allow_html=True)


def insight(key: str, value: str, desc: str, tone: str = ""):
    st.markdown(f'<div class="insight {tone}"><div class="k">{key}</div><div class="v">{value}</div>'
                f'<div class="d">{_md(desc)}</div></div>', unsafe_allow_html=True)


def feature(icon: str, title: str, text: str):
    st.markdown(f'<div class="feature"><div class="ic">{icon}</div><h4>{title}</h4><p>{_md(text)}</p></div>',
                unsafe_allow_html=True)


def takeaway(text: str):
    st.markdown(f'<div class="takeaway">💡 {_md(text)}</div>', unsafe_allow_html=True)


def plain(text: str, title: str = "In plain words"):
    st.markdown(f'<div class="plain"><b class="t">{title}</b>{_md(text)}</div>', unsafe_allow_html=True)


def note(text: str):
    st.markdown(f'<div class="note">{_md(text)}</div>', unsafe_allow_html=True)


def step(n, title: str, text: str = ""):
    st.markdown(f'<div class="step"><div class="n">{n}</div><div class="s"><b>{title}</b><span>{_md(text)}</span></div></div>',
                unsafe_allow_html=True)


def sidebar_brand():
    st.sidebar.markdown('<div class="brand"><div class="logo">✈</div><div><div class="name">Flight Delay Lab</div>'
                        '<div class="sub">U.S. flights · delay risk model</div></div></div>', unsafe_allow_html=True)


def sidebar_info(model_name: str):
    st.sidebar.divider()
    st.sidebar.markdown(
        '<div class="side-info"><b>Data</b><span>U.S. Bureau of Transportation Statistics, 12 monthly files (2025–2026)</span>'
        f'<b>Model</b><span>{model_name}, probability of arriving 15+ min late</span>'
        '<b>Code</b><span><a href="https://github.com/DB-SIROJ/ML_CW1_FLIGHT_DELAY" style="color:#6EE7D7">GitHub repository</a></span></div>',
        unsafe_allow_html=True)


def footer():
    st.markdown('<div class="footer"><span>Flight Delay Lab · Machine Learning and Data Analytics coursework · Student 00017497</span>'
                '<span>Data: U.S. Bureau of Transportation Statistics &amp; OurAirports (public domain)</span></div>',
                unsafe_allow_html=True)


GLOSSARY = {
    "Delayed flight": "A flight that arrives 15 minutes or more after its scheduled time (the official U.S. DOT definition).",
    "Feature": "A piece of information the model uses, e.g. the departure hour or the airline.",
    "Training / test set": "The model learns from older flights (Jan 2025 – Jun 2026) and is graded on the newest flights (Aug–Sep 2026), which it has never seen.",
    "Probability": "The model's estimated chance that a flight will be late, from 0 % to 100 %.",
    "Threshold": "The probability above which a flight is called 'likely delayed'. Lower thresholds raise more alarms.",
    "Recall (TPR)": "Of all flights that really were late, the share the model caught.",
    "Specificity (TNR)": "Of all flights that were on time, the share the model correctly left alone.",
    "Precision": "Of all flights the model flagged as late, the share that really were late.",
    "F1 score": "One score that balances precision and recall (their harmonic mean).",
    "ROC-AUC": "Pick one late and one on-time flight at random: the chance the model gives the late one a higher risk. 0.5 = coin flip, 1.0 = perfect.",
    "PR-AUC": "How precise the model stays as it tries to catch more delays. Random guessing scores the share of late flights (≈ 0.25 here).",
    "Brier score": "Average squared gap between predicted probabilities and what happened. Lower means more trustworthy probabilities.",
    "Data leakage": "Accidentally giving the model information it would not have at prediction time, which makes it look better than it is.",
    "Overfitting": "When a model memorises the training data instead of learning general patterns.",
    "SHAP value": "How much one factor pushed a specific prediction up or down compared with an average flight.",
}
