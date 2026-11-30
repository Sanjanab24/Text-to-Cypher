import json

import altair as alt
import pandas as pd
import streamlit as st

from app_utils import RESULTS


@st.cache_data
def numbers():
    unseen = {k: v["overall"]["exec_acc"]
              for k, v in json.load(open(RESULTS / "compare_test_unseen_1000_eg.json")).items()}

    def financial(name):
        rows = json.load(open(RESULTS / f"{name}.json", encoding="utf-8"))
        return round(100 * sum(r["gat"]["exec_guided"] for r in rows) / len(rows), 1)

    return (unseen["baseline_t5:test_unseen"], unseen["gat_t5:test_unseen.sample1000.eg"],
            financial("aml_check"), financial("aml_check_gat_aml_v3"),
            financial("aml_check_gat_aml_v3_repaired"))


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


base, ours, zero, adapted, repaired = numbers()
st.caption("EVALUATION  /  EXECUTION ACCURACY")
st.title("The results", icon=":material/analytics:")
st.caption("Correct means the generated query returned the same result as the reference query.")
st.space("large")
left, right = st.columns(2, gap="large")
with left:
    st.subheader("Financial graph", icon=":material/account_balance:")
    st.caption("Execution accuracy · 55 questions")
    bars([("Zero-shot", zero), ("Fine-tuned GAT", adapted), ("GAT + repair", repaired)],
         ["#6D8298", "#5B8DEF", "#41C6B4"],
         f"Financial execution accuracy rises from {zero:.1f}% to {adapted:.1f}% after fine-tuning "
         f"and {repaired:.1f}% after repair")
    st.caption("19/55 zero-shot · 43/55 fine-tuned · 49/55 with repair")
with right:
    st.subheader("New graph schemas", icon=":material/hub:")
    st.caption("Execution accuracy · 1,000 questions")
    bars([("CodeT5+", base), ("CodeT5+ + GAT", ours)], ["#6D8298", "#41C6B4"],
         f"GAT reaches {ours:.1f}% versus {base:.1f}% for CodeT5+ on unseen schemas")
    st.caption(f"GAT improves over CodeT5+ by {ours-base:.1f} percentage points.")

st.space("medium")
st.caption("The repair rules were refined on the 55 financial questions shown here. "
           "An independent held-out set is needed to measure generalization.")
