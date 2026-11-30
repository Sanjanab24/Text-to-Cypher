"""Demo app: natural language -> Cypher with the baseline and the GAT model.

Run from C:\\Projects\\NLP_SEE (Neo4j must be running):
    .venv\\Scripts\\streamlit.exe run streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

st.set_page_config(page_title="GraphLens | Financial text-to-Cypher", page_icon=":material/hub:",
                   layout="wide", initial_sidebar_state="collapsed")

page = st.navigation(
    [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/home:", default=True),
        st.Page("app_pages/ask.py", title="Try the model", icon=":material/chat:"),
        st.Page("app_pages/results.py", title="Results", icon=":material/bar_chart:"),
        st.Page("app_pages/how_it_works.py", title="Method", icon=":material/account_tree:"),
        st.Page("app_pages/schema.py", title="Graph schema", icon=":material/hub:"),
    ],
    position="top",
)
page.run()
