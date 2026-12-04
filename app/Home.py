"""Entry point: top navigation and the shared look. Run with `streamlit run app/Home.py`."""
import streamlit as st

st.set_page_config(page_title="Flight Delay Lab", page_icon="✈️", layout="wide", initial_sidebar_state="collapsed")

from ui import footer, inject_css  # noqa: E402
from utils import load_metadata  # noqa: E402

pages = [
    st.Page("views/overview.py", title="Departures", icon=":material/flight_takeoff:", default=True),
    st.Page("views/checker.py", title="Check a flight", icon=":material/search:"),
    st.Page("views/dashboard.py", title="Delay patterns", icon=":material/bar_chart:"),
    st.Page("views/performance.py", title="How good is the model?", icon=":material/verified:"),
    st.Page("views/lab.py", title="Train your own", icon=":material/tune:"),
    st.Page("views/method.py", title="Data & method", icon=":material/menu_book:"),
]
inject_css()
nav = st.navigation(pages, position="top")
nav.run()
footer(load_metadata()["final_model"])
