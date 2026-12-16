import json

import altair as alt
import pandas as pd
import streamlit as st

from app_utils import RESULTS


@st.cache_data
def numbers():
    unseen = {k: v["overall"]["exec_acc"]
              for k, v in json.load(open(RESULTS / "compare_test_unseen_1000_eg.json")).items()}

    raw = json.loads((RESULTS / "aml_holdout_v2_raw.json").read_text(encoding="utf-8"))
    score = lambda key, mode: round(100 * sum(r[key][mode] for r in raw) / len(raw), 1)
    categories = []
    for category in sorted({r["category"] for r in raw}):
        group = [r for r in raw if r["category"] == category]
        categories.append({"Category": category.replace("_", " "),
                           "CodeT5+": f"{sum(r['baseline']['exec_guided'] for r in group)}/{len(group)}",
                           "GAT": f"{sum(r['gat']['exec_guided'] for r in group)}/{len(group)}"})
    return (unseen["baseline_t5:test_unseen"], unseen["gat_t5:test_unseen.sample1000.eg"],
            score("baseline", "exec_guided"), score("gat", "exec_top"),
            score("gat", "exec_guided"), categories)


def bars(data, colors, alt_text):
    chart = (alt.Chart(pd.DataFrame(data, columns=["model", "accuracy"]))
             .mark_bar(cornerRadiusEnd=5, size=30)
             .encode(y=alt.Y("model:N", sort=None, title=None, axis=alt.Axis(labelFontSize=13, labelLimit=170)),
                     x=alt.X("accuracy:Q", title="Correct answers (%)", scale=alt.Scale(domain=[0, 100])),
                     color=alt.Color("model:N", sort=None, scale=alt.Scale(range=colors), legend=None),
                     tooltip=["model", alt.Tooltip("accuracy:Q", format=".1f")]))
    labels = chart.mark_text(align="left", dx=8, fontSize=15, fontWeight="bold").encode(
        text=alt.Text("accuracy:Q", format=".1f"), color=alt.value("#EAF1F7"))
    st.altair_chart((chart + labels).properties(height=230), alt=alt_text)


base, ours, financial_base, financial_top, financial_gat, categories = numbers()
st.caption("EVALUATION  /  EXECUTION ACCURACY")
st.title("The results", icon=":material/analytics:")
st.caption("Correct means the generated query returned the same result as the reference query.")
st.space("large")
left, right = st.columns(2, gap="large")
with left:
    st.subheader("Financial graph", icon=":material/account_balance:")
    st.caption("Execution accuracy · 50 new test questions")
    bars([("CodeT5+", financial_base), ("GAT top query", financial_top),
          ("GAT + execution", financial_gat)],
         ["#6D8298", "#5B8DEF", "#41C6B4"],
         f"On 50 financial test questions, GAT with execution checking reaches {financial_gat:.1f}% "
         f"versus {financial_base:.1f}% for CodeT5+; its top query reaches {financial_top:.1f}%")
    st.caption("32/50 baseline · 36/50 GAT top query · 40/50 GAT with execution checking")
with right:
    st.subheader("New graph schemas", icon=":material/hub:")
    st.caption("Execution accuracy · 1,000 questions")
    bars([("CodeT5+", base), ("CodeT5+ + GAT", ours)], ["#6D8298", "#41C6B4"],
         f"GAT reaches {ours:.1f}% versus {base:.1f}% for CodeT5+ on unseen schemas")
    st.caption(f"GAT improves over CodeT5+ by {ours-base:.1f} percentage points.")

st.space("medium")
st.caption("GAT with execution checking leads by 16 percentage points on this test. "
           "Five questions share each of ten templates, so the result needs confirmation on broader questions.")
with st.expander("Results by financial question type"):
    st.dataframe(pd.DataFrame(categories), hide_index=True,
                 alt="Correct answers by question type for CodeT5+ and GAT on the held-out financial set")
