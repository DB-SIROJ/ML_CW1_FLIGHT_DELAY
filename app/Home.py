"""Entry point: navigation and the shared look. Run with `streamlit run app/Home.py`."""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Flight Delay Lab", page_icon="✈️", layout="wide")

from ui import footer, inject_css, sidebar_info  # noqa: E402
from utils import load_metadata  # noqa: E402

pages = {
    "": [st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True)],
    "Explore": [
        st.Page("views/dashboard.py", title="Delay dashboard", icon=":material/monitoring:"),
        st.Page("views/checker.py", title="Delay checker", icon=":material/flight_takeoff:"),
    ],
    "Model": [
        st.Page("views/performance.py", title="Model performance", icon=":material/query_stats:"),
        st.Page("views/lab.py", title="Model lab", icon=":material/science:"),
        st.Page("views/method.py", title="Data & method", icon=":material/description:"),
    ],
}
inject_css()
st.logo(str(Path(__file__).parent / "static" / "logo.png"), size="large", icon_image=str(Path(__file__).parent / "static" / "icon.png"))
nav = st.navigation(pages)
sidebar_info(load_metadata()["final_model"])
nav.run()
footer()
