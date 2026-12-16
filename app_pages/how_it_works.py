import streamlit as st

st.caption("METHOD  /  MODEL ARCHITECTURE")
st.title("How it works", icon=":material/account_tree:")
st.write("The model reads the question and the graph structure, generates candidate queries, and checks them "
         "against Neo4j before showing an answer.")

st.mermaid_chart("""
graph LR
    Q[Question +<br/>database schema] --> E[Text encoder<br/>CodeT5+]
    Q --> G[GAT schema encoder<br/>links words to the schema]
    E --> D[Decoder writes<br/>4 candidate queries]
    G --> D
    D --> X{Execution check<br/>on Neo4j}
    X --> C[Cypher + answer]
""", alt="Question and schema pass through CodeT5+ and GAT; candidate Cypher is checked on Neo4j")

c1, c2, c3 = st.columns(3)
with c1.container(border=True, height="stretch"):
    st.markdown(":material/text_fields: **1. Read the question**")
    st.caption("A pretrained Transformer (CodeT5+, 220M parameters) reads the question together with the "
               "database schema written as text. This model alone is our baseline.")
with c2.container(border=True, height="stretch"):
    st.markdown(":material/hub: **2. Link words to the schema (GAT)**")
    st.caption("Each label, relationship and property becomes a node in a small graph. Nodes attend to the "
               "question, then graph attention passes this along the schema's relationships, so the decoder "
               "knows which parts of the database the question is about.")
with c3.container(border=True, height="stretch"):
    st.markdown(":material/fact_check: **3. Check and run**")
    st.caption("The decoder proposes 4 queries. Neo4j execution selects the first valid query "
               "that returns rows; the gold answer is never used.")

with st.expander("Training and evaluation"):
    st.markdown("""
- **Training data:** Mind the Query benchmark, 27,529 question-Cypher pairs over 11 databases. Train on 7,
  validate on 1, test on 3 databases never seen in training.
- **Financial domain:** IBM AMLworld transactions (5.1 million transfers) loaded into Neo4j. The v6 GAT was
  selected on previously scored development questions and evaluated on 50 new questions from ten template families.
- **Financial adaptation:** the v6 checkpoint continues from v5 using 938 unique financial pairs, including
  438 new examples focused on multi-condition queries, plus 500 replay pairs from Mind the Query.
- **Metric:** execution accuracy, meaning the generated query returns the same answer as the reference query.
- **New test result:** GAT top query 36/50; GAT with execution checking 40/50; matched CodeT5+ 32/50.
- **Evaluation limit:** five questions share each template family. The test is one financial graph snapshot;
  the result needs confirmation on broader questions and other financial graphs.
""")
