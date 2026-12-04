"""Design system "Departure board".

Warm paper background, airport-signage black and yellow, monospaced figures like a split-flap board.
Navigation sits at the top (no sidebar). Green = on time, amber = caution, red = delayed.
"""
import re

import plotly.express as px
import plotly.io as pio
import streamlit as st

C = {
    "paper": "#F5F3EE", "board": "#15171C", "board2": "#22252D", "yellow": "#FFB800", "yellow_l": "#FFF1C7",
    "green": "#1F9D55", "amber": "#F08C00", "red": "#E5484D", "text": "#1C1C1E", "muted": "#6B6B70", "line": "#E4E0D6",
}
MODEL_COLORS = {"Logistic Regression": "#8E8E93", "Decision Tree": "#C9A227", "Random Forest": "#3D8B6A",
                "LightGBM": "#15171C", "Baseline (prior)": "#D1CEC6"}
RISK = ["#1F9D55", "#F5C542", "#F08C00", "#E5484D"]

pio.templates["board"] = pio.templates["simple_white"]
pio.templates["board"].layout.update(
    font=dict(family="Inter, sans-serif", size=13, color=C["text"]),
    colorway=[C["board"], C["yellow"], C["green"], C["red"], "#8E8E93", C["amber"]],
    title=dict(font=dict(size=15, family="Space Grotesk, Inter, sans-serif"), x=0, xanchor="left"),
    margin=dict(t=46, l=6, r=6, b=6), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(showgrid=False, linecolor="#CFCAC0"), yaxis=dict(gridcolor="#ECE8DF", linecolor="rgba(0,0,0,0)"),
)
pio.templates.default = "board"
px.defaults.template = "board"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');
html, body, p, li, td, th, label, input, textarea, div[data-testid="stMarkdownContainer"] {{font-family: 'Inter', sans-serif;}}
h1, h2, h3, h4 {{font-family: 'Space Grotesk', 'Inter', sans-serif !important; letter-spacing: -0.02em; color: {C['text']};}}
span[data-testid="stIconMaterial"] {{font-family: 'Material Symbols Rounded' !important;}}
.stApp {{background: {C['paper']};}}
.block-container {{padding-top: 4.6rem; max-width: 1220px;}}
section[data-testid="stSidebar"], [data-testid="collapsedControl"] {{display: none;}}
header[data-testid="stHeader"] {{background: {C['board']}; border-bottom: 3px solid {C['yellow']};}}
header[data-testid="stHeader"] * {{color: #E9E6DF;}}
header[data-testid="stHeader"] a[aria-current="page"], header[data-testid="stHeader"] [aria-selected="true"] {{color: {C['yellow']} !important;}}
.mono {{font-family: 'JetBrains Mono', monospace;}}

/* page title */
.gate {{display:inline-flex; gap:.5rem; align-items:center; font-family:'JetBrains Mono', monospace; font-size:.74rem; font-weight:700;
        background:{C['board']}; color:{C['yellow']}; padding:.22rem .6rem; border-radius:4px; letter-spacing:.06em;}}
.gate span {{color:#E9E6DF; font-weight:500;}}
.title h1 {{font-size: 2.5rem; margin: .45rem 0 .2rem 0; padding: 0;}}
.title p {{color: {C['muted']}; font-size: 1.05rem; max-width: 860px; margin: 0 0 1.1rem 0;}}

/* stat strip (board) */
.strip {{display:grid; grid-template-columns: repeat(var(--n), 1fr); background:{C['board']}; border-radius: 8px; overflow:hidden; margin: .4rem 0 1.2rem 0;}}
.strip .cell {{padding: .85rem 1.1rem; border-right: 1px solid #2E323B;}}
.strip .cell:last-child {{border-right: none;}}
.strip .k {{font-size:.68rem; letter-spacing:.1em; text-transform:uppercase; color:#A3A09A;}}
.strip .v {{font-family:'JetBrains Mono', monospace; font-size:1.7rem; font-weight:700; color:{C['yellow']}; line-height:1.2;}}
.strip .d {{font-size:.76rem; color:#C9C5BD;}}

/* ticket card */
.st-key-hero_cta [data-testid="stPageLink"] a {{background:{C['board']}; border-radius:6px; padding:.55rem .9rem; justify-content:center;}}
.st-key-hero_cta [data-testid="stPageLink"] a p, .st-key-hero_cta [data-testid="stPageLink"] a span {{color:{C['yellow']} !important; font-weight:600;}}
.st-key-hero_cta [data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stPageLink"] a {{background:white; border:1.5px solid {C['board']};}}
.st-key-hero_cta [data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stPageLink"] a p,
.st-key-hero_cta [data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stPageLink"] a span {{color:{C['board']} !important;}}
[class*="st-key-card_"] {{background:white; border-radius:6px; border-top:3px solid {C['yellow']}; box-shadow:0 1px 2px rgba(0,0,0,.06);
  padding-bottom:.6rem; display:flex; flex-direction:column; justify-content:space-between; height:100%;}}
[class*="st-key-card_"] .ticket {{box-shadow:none; border-top:none; background:transparent;}}
[class*="st-key-card_"] [data-testid="stPageLink"] {{padding:0 1.1rem;}}
[class*="st-key-card_"] [data-testid="stPageLink"] a p {{font-weight:600;}}
.ticket {{background:white; border-radius: 6px; padding: 1rem 1.1rem; border-top: 3px solid {C['yellow']};
          box-shadow: 0 1px 2px rgba(0,0,0,.06), 0 4px 14px rgba(0,0,0,.04); height:100%;}}
.ticket .tag {{display:inline-block; font-size:.68rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; padding:.12rem .5rem;
               border-radius:3px; background:{C['yellow_l']}; color:#7A5600;}}
.ticket .tag.g {{background:#DDF3E6; color:#145C34;}} .ticket .tag.r {{background:#FDE2E3; color:#8B1D21;}}
.ticket h4 {{margin:.45rem 0 .25rem 0; font-size:1.25rem;}}
.ticket p {{margin:0; color:{C['muted']}; font-size:.9rem;}}
.ticket .big {{font-family:'JetBrains Mono', monospace; font-size:1.55rem; font-weight:700; margin:.35rem 0 .15rem 0; color:{C['text']};}}
.callout {{border-left: 3px solid {C['yellow']}; background: #FFFBEF; padding:.6rem .9rem; margin:.2rem 0 1rem 0; color:#3D3A33;
           font-size:.93rem; border-radius: 0 6px 6px 0;}}
.callout b.t {{font-family:'JetBrains Mono', monospace; font-size:.7rem; letter-spacing:.08em; color:#7A5600; margin-right:.4rem;}}
.note {{color:{C['muted']}; font-size:.85rem; margin:.15rem 0 .4rem 0;}}
.section {{display:flex; align-items:center; gap:.6rem; margin: 1.6rem 0 .6rem 0;}}
.section .n {{font-family:'JetBrains Mono', monospace; font-weight:700; color:{C['board']}; background:{C['yellow']}; border-radius:4px;
              padding:.05rem .45rem; font-size:.85rem;}}
.section h3 {{margin:0; padding:0; font-size:1.35rem;}}

/* departure board */
.board {{background:{C['board']}; border-radius: 10px; padding: .9rem 1rem 1rem 1rem; color:#E9E6DF; font-family:'JetBrains Mono', monospace;}}
.board .head {{display:flex; justify-content:space-between; align-items:center; color:{C['yellow']}; font-weight:700; letter-spacing:.12em; font-size:.8rem;
               padding-bottom:.5rem; border-bottom:1px solid #2E323B; margin-bottom:.3rem;}}
.board table {{width:100%; border-collapse:collapse; font-size:.84rem;}}
.board th {{color:#8D8A84; font-weight:500; text-align:left; font-size:.68rem; letter-spacing:.1em; padding:.35rem .3rem;}}
.board td {{padding:.42rem .3rem; border-top:1px solid #23262E; color:#F2EFE8;}}
.board td.y {{color:{C['yellow']};}}
.flap {{display:inline-block; background:#0C0D10; border-radius:3px; padding:.05rem .35rem; margin-right:1px;}}
.status {{font-weight:700; padding:.08rem .45rem; border-radius:3px; font-size:.75rem;}}

/* result banner (checker) */
.result {{background:{C['board']}; color:#F2EFE8; border-radius:10px; padding:1.1rem 1.3rem; font-family:'JetBrains Mono', monospace;}}
.result .row1 {{display:flex; flex-wrap:wrap; gap:1.6rem; align-items:flex-end;}}
.result .lbl {{font-size:.66rem; letter-spacing:.12em; color:#8D8A84; text-transform:uppercase;}}
.result .val {{font-size:1.25rem; font-weight:700; color:#F2EFE8;}}
.result .pct {{font-size:3.4rem; font-weight:700; line-height:1; color:{C['yellow']};}}
.result .msg {{font-family:'Inter', sans-serif; color:#C9C5BD; font-size:.92rem; margin-top:.6rem;}}
.pillstat {{font-family:'Inter', sans-serif; display:inline-block; font-weight:700; font-size:.8rem; padding:.18rem .6rem; border-radius:999px;}}

.footer {{margin-top: 2.8rem; padding: 1rem 0 .4rem 0; border-top: 2px solid {C['board']}; color:{C['muted']}; font-size:.8rem;
          display:flex; justify-content:space-between; flex-wrap:wrap; gap:.5rem;}}
.footer b {{color:{C['text']};}}
div[data-testid="stVerticalBlockBorderWrapper"] {{background: white; border-radius: 8px; border-color: {C['line']} !important;}}
div[data-testid="stPopover"] button {{background: white;}}
</style>
"""


def _md(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def title(gate: str, name: str, lede: str = ""):
    st.markdown(f'<div class="title"><span class="gate">{gate} <span>· U.S. FLIGHT DELAYS 2025–26</span></span>'
                f'<h1>{name}</h1>{f"<p>{_md(lede)}</p>" if lede else ""}</div>', unsafe_allow_html=True)


def strip(items):
    """Black board band of headline numbers: items = [(label, value, detail), ...]."""
    cells = "".join(f'<div class="cell"><div class="k">{k}</div><div class="v">{v}</div><div class="d">{_md(d)}</div></div>' for k, v, d in items)
    st.markdown(f'<div class="strip" style="--n:{len(items)}">{cells}</div>', unsafe_allow_html=True)


def ticket(tag: str, head: str, text: str, big: str = "", tone: str = ""):
    st.markdown(f'<div class="ticket"><span class="tag {tone}">{tag}</span>{f"<div class=big>{big}</div>" if big else ""}'
                f'<h4>{head}</h4><p>{_md(text)}</p></div>', unsafe_allow_html=True)


def callout(text: str, label: str = "NOTE"):
    st.markdown(f'<div class="callout"><b class="t">{label}</b>{_md(text)}</div>', unsafe_allow_html=True)


def takeaway(text: str):
    callout(text, "TAKEAWAY")


def note(text: str):
    st.markdown(f'<div class="note">{_md(text)}</div>', unsafe_allow_html=True)


def section(n, name: str):
    st.markdown(f'<div class="section"><span class="n">{n}</span><h3>{name}</h3></div>', unsafe_allow_html=True)


def risk_colour(p: float, thr: float) -> str:
    return C["red"] if p >= max(thr * 1.6, 0.40) else (C["amber"] if p >= thr else C["green"])


def footer(model_name: str):
    st.markdown(f'<div class="footer"><span><b>Flight Delay Lab</b> · Machine Learning and Data Analytics coursework · Student 00017497 · '
                f'model: {model_name}</span><span>Data: U.S. Bureau of Transportation Statistics &amp; OurAirports (public domain) · '
                '<a href="https://github.com/DB-SIROJ/ML_CW1_FLIGHT_DELAY">source code</a></span></div>', unsafe_allow_html=True)


GLOSSARY = {
    "Delayed flight": "Arrives 15 minutes or more after its scheduled time (the official U.S. DOT definition).",
    "Feature": "A piece of information the model uses, e.g. the departure hour or the airline.",
    "Training / test set": "The model learns from older flights (Jan 2025 – Jun 2026) and is graded on the newest (Aug–Sep 2026), which it never saw.",
    "Probability": "The model's estimated chance that a flight will be late, from 0 % to 100 %.",
    "Threshold": "The probability above which a flight is called 'likely delayed'. Lower thresholds raise more alarms.",
    "Recall (TPR)": "Of all flights that really were late, the share the model caught.",
    "Specificity (TNR)": "Of all flights that were on time, the share the model correctly left alone.",
    "Precision": "Of all flights the model flagged as late, the share that really were late.",
    "F1 score": "One score that balances precision and recall.",
    "ROC-AUC": "Pick one late and one on-time flight at random: the chance the model ranks the late one higher. 0.5 = coin flip.",
    "PR-AUC": "How precise the model stays as it tries to catch more delays. Random guessing scores the share of late flights (≈ 0.25).",
    "Brier score": "Average squared gap between predicted probabilities and outcomes. Lower = more trustworthy probabilities.",
    "Data leakage": "Giving the model information it would not have at prediction time, which makes it look better than it is.",
    "Overfitting": "Memorising the training data instead of learning general patterns.",
    "SHAP value": "How much one factor pushed a specific prediction up or down compared with an average flight.",
}
