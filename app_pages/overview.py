"""Project landing page for the financial text-to-Cypher demo."""
import json

import streamlit as st

from app_utils import RESULTS


@st.cache_data
def highlights():
    unseen = json.loads((RESULTS / "compare_test_unseen_1000_eg.json").read_text(encoding="utf-8"))
    baseline_unseen = unseen["baseline_t5:test_unseen"]["overall"]["exec_acc"]
    gat_unseen = unseen["gat_t5:test_unseen.sample1000.eg"]["overall"]["exec_acc"]
    raw = json.loads((RESULTS / "aml_check_gat_aml_v3.json").read_text(encoding="utf-8"))
    repaired = json.loads((RESULTS / "aml_check_gat_aml_v3_repaired.json").read_text(encoding="utf-8"))
    return baseline_unseen, gat_unseen, sum(r["gat"]["exec_guided"] for r in raw), \
        sum(r["gat"]["exec_guided"] for r in repaired), len(repaired)


baseline_unseen, gat_unseen, raw_correct, repaired_correct, financial_n = highlights()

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
    st.caption("FINANCIAL GRAPH · 55 QUESTIONS")
    st.metric("GAT with schema/value repair", f"{100 * repaired_correct / financial_n:.1f}%",
              border=False)
    st.caption(f"{repaired_correct} correct answers · Raw fine-tuned GAT: "
               f"{raw_correct}/{financial_n} ({100 * raw_correct / financial_n:.1f}%)")

st.space("medium")
st.caption(f"On unseen graph schemas, GAT reached {gat_unseen:.1f}% versus {baseline_unseen:.1f}% "
           "for the CodeT5+ baseline. Explore the full comparison on the Results page.")
st.page_link("app_pages/results.py", label="Explore results", icon=":material/arrow_forward:")
st.caption("Repair rules were developed using these financial questions; independent evaluation is still needed.")
