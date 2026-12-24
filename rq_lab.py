"""Streamlit lab for the 20 open research questions. Run: streamlit run rq_lab.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from experiments_rq import OUT, RQS

st.set_page_config(page_title="FSNN RQ Lab", page_icon="🔬", layout="wide")
st.title("🔬 FSNNCluster — Open Research Questions Lab")

rq = st.sidebar.selectbox("Research question", list(RQS),
                          format_func=lambda i: f"RQ{i} — {RQS[i][0]}")
st.sidebar.markdown("**Experiment settings**")
task = st.sidebar.selectbox("Task", ["spiral", "rings", "xor12", "xor20", "digits"])
epochs = st.sidebar.slider("Epochs per config", 5, 80, 25, 5)
m = st.sidebar.slider("Neurons per cluster", 8, 32, 16)
seed = st.sidebar.number_input("Seed", 0, 9999, 0)
st.sidebar.caption("Defaults are intentionally small so experiments finish in minutes. "
                   "Increase epochs for more reliable numbers.")

st.subheader(f"RQ{rq} — {RQS[rq][0]}")
st.markdown(RQS[rq][1])


def chart_for(rq_id, df):
    if rq_id == 7:
        return px.line(df, x="cross_ratio", y="arrival_step", markers=True)
    if rq_id == 10:
        return px.bar(df, x="cluster", y="probe_acc")
    if rq_id == 11:
        return px.line(df, x="cross_ratio", y=["rho_final", "conv_steps", "test_acc"], markers=True)
    if rq_id == 12:
        return px.line(df, x="length", y="test_acc", color="task_type", markers=True)
    if rq_id == 16:
        return px.scatter(df, x="pc1", y="pc2", color="class", opacity=0.7)
    if rq_id == 17:
        return px.line(df, x="neurons", y=["sec_per_epoch", "params"], markers=True)
    if rq_id == 19:
        return None
    if rq_id == 20:
        return px.bar(df, x="N", y=["dense_ms", "sparse_ms"], barmode="group", log_y=True)
    num = df.select_dtypes("number").columns.tolist()
    cat = [c for c in df.columns if df[c].dtype == object]
    if cat:
        return px.bar(df, x=cat[0], y=num)
    return px.line(df.reset_index(), y=num)


if st.button("▶️ Run experiment", type="primary"):
    with st.status(f"Running RQ{rq}…", expanded=True) as st_:
        df = RQS[rq][2](task=task, epochs=epochs, m=m, seed=int(seed))
        st_.write(f"Done — {len(df)} rows.")
    st.session_state["rq"] = {"id": rq, "df": df}

res = st.session_state.get("rq")
if res:
    st.dataframe(res["df"], use_container_width=True)
    fig = chart_for(res["id"], res["df"])
    if fig is not None:
        fig.update_layout(height=440)
        st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("📁 Saved results (from `python experiments_rq.py …`)")
files = sorted(OUT.glob("rq*.csv"), reverse=True) if OUT.exists() else []
if not files:
    st.info("No saved CSVs yet.")
for f in files[:12]:
    with st.expander(f.name):
        df = pd.read_csv(f)
        st.dataframe(df, use_container_width=True)
        try:
            rid = int(f.stem.split("_")[0][2:])
            fig = chart_for(rid, df)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True, key=f"c_{f.name}")
        except Exception:
            pass
