"""Project landing page for the financial text-to-Cypher demo."""
import json

import streamlit as st

from app_utils import RESULTS


@st.cache_data
def highlights():
    unseen = json.loads((RESULTS / "compare_test_unseen_1000_eg.json").read_text(encoding="utf-8"))
    baseline_unseen = unseen["baseline_t5:test_unseen"]["overall"]["exec_acc"]
    gat_unseen = unseen["gat_t5:test_unseen.sample1000.eg"]["overall"]["exec_acc"]
    financial = json.loads((RESULTS / "aml_holdout_v2_raw.json").read_text(encoding="utf-8"))
    return (baseline_unseen, gat_unseen,
            sum(r["baseline"]["exec_guided"] for r in financial),
            sum(r["gat"]["exec_guided"] for r in financial), len(financial))


baseline_unseen, gat_unseen, baseline_correct, gat_correct, financial_n = highlights()

st.space("medium")
st.caption("FINANCIAL TEXT-TO-CYPHER")
st.title("Ask the graph. Get an answer.")
st.write("A graph attention model translates plain-English questions into Cypher for financial transactions.")
st.space("small")
with st.container(horizontal=True):
    st.page_link("app_pages/ask.py", label="Try the demo", icon=":material/arrow_forward:")
    st.page_link("app_pages/how_it_works.py", label="How it works", icon=":material/account_tree:")

st.space("large")
with st.container(border=True):
    st.caption("FINANCIAL GRAPH · 50 NEW TEST QUESTIONS")
    st.metric("GAT execution accuracy", f"{100 * gat_correct / financial_n:.1f}%",
              border=False)
    st.caption(f"{gat_correct}/{financial_n} correct · matched CodeT5+ baseline: "
               f"{baseline_correct}/{financial_n} ({100 * baseline_correct / financial_n:.1f}%)")

st.space("medium")
st.caption(f"On unseen graph schemas, GAT reached {gat_unseen:.1f}% versus {baseline_unseen:.1f}% "
           "for the CodeT5+ baseline. Explore the full comparison on the Results page.")
st.page_link("app_pages/results.py", label="Explore results", icon=":material/arrow_forward:")
st.caption("The 91/100 v6 score used development questions. The 50-question result above is the new test result.")
