import pandas as pd
import streamlit as st

from app_utils import GRAPHS, demo_run, device, driver, examples, model

DATABASES = ["aml", "covid", "healthcare", "wwc", "bloom50", "legis_graph", "pole", "twitter_trolls", "osm", "gdsc",
             "er"]


class NoAnswer(Exception):
    """Raised inside the cached function so failed answers (e.g. timeouts) are not cached."""


@st.cache_data(show_spinner=False, max_entries=500)
def _ask(graph, question):
    from neo4j.exceptions import AuthError, ServiceUnavailable

    try:
        driver().verify_connectivity()
    except ServiceUnavailable:
        raise NoAnswer({"cypher": "", "raw_cypher": "", "cols": [], "rows": [],
                        "err": "Neo4j is not reachable at the address in .env. Start the Neo4j instance, "
                               "wait for it to become available, then try again.", "error_kind": "database"})
    except AuthError:
        raise NoAnswer({"cypher": "", "raw_cypher": "", "cols": [], "rows": [],
                        "err": "Neo4j rejected the login. Check NEO4J_USER and NEO4J_PASSWORD in .env.",
                        "error_kind": "database"})

    from cypher_repair import repair_candidates
    from inference import answer, candidates

    m, tok, gat = model(demo_run(graph))
    raw_cands = candidates(m, tok, gat, question, graph, device())
    cands = raw_cands
    if graph == "aml" and demo_run(graph) != "gat_aml_v6":
        cands = repair_candidates(driver(), question, cands, graph)
    k, cols, rows, err = answer(driver(), cands, graph)
    res = {"cypher": cands[k], "raw_cypher": raw_cands[0], "cols": cols, "rows": rows, "err": err}
    if err:
        raise NoAnswer(res)
    return res


def ask(graph, question):
    try:
        return _ask(graph, question)
    except NoAnswer as e:
        return e.args[0]


def show(v):
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.2f}"
    return str(v)


st.title("Try the model", icon=":material/chat:")
st.caption("Ask a question in plain English. The model returns the answer and the Cypher it ran.")
st.space("medium")
graph = st.selectbox("Graph database", DATABASES, format_func=lambda g: GRAPHS[g][0],
                     key="ask_db", width=420)
samples = [e["question"] for e in examples(graph)][:3]
picked = st.pills("Example questions", samples, key=f"ask_sample_{graph}")
with st.form("ask_form", border=False):
    question = st.text_input("Your question", value=picked or "",
                             placeholder="e.g. Which entity owns the most accounts?")
    asked = st.form_submit_button("Ask the graph", type="primary", icon=":material/arrow_forward:")

if asked and question.strip():
    with st.spinner("Thinking..."):
        st.session_state.ask_last = (graph, question.strip(), ask(graph, question.strip()))

last = st.session_state.get("ask_last")
if last and last[0] == graph:
    _, q, res = last
    rows, cols = res["rows"], res["cols"]
    st.subheader("Answer", icon=":material/verified:")
    with st.container(border=True):
        st.caption(q)
        if res["err"]:
            message = (res["err"] if res.get("error_kind") == "database"
                       else "The generated query could not be executed. Try rephrasing the question.")
            st.error(message, icon=":material/error:")
        elif not rows:
            st.info("The query ran successfully but returned no rows. Try another question or value.",
                    icon=":material/info:")
        elif len(rows) == 1 and len(cols) == 1:
            st.header(show(rows[0][0]), anchor=False)
        elif len(rows) == 1:
            st.header(show(rows[0][0]), anchor=False)
            st.caption(" · ".join(f"{c}: {show(v)}" for c, v in zip(cols[1:], rows[0][1:])))
        else:
            df = pd.DataFrame([[show(v) for v in r] for r in rows], columns=cols)
            st.dataframe(df, hide_index=True, height=min(360, 38 + 35 * len(df)), alt="Answer")
    if res["cypher"]:
        with st.expander("Inspect the generated Cypher", icon=":material/code:"):
            if res.get("raw_cypher") != res["cypher"]:
                st.caption("Top raw GAT candidate")
                st.code(res["raw_cypher"], language="cypher", wrap_lines=True)
                st.caption("Selected query after execution checks")
            st.code(res["cypher"], language="cypher", wrap_lines=True)
