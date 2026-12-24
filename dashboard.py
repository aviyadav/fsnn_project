"""Streamlit visualization lab for FSNNCluster.  Run:  streamlit run dashboard.py"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch

from fsnn_data import get_task
from fsnn_geometry import GOLDEN_ANGLE, build_graph, graph_stats, make_geometry
from fsnn_model import make_model
from train import RUNS, train_model

st.set_page_config(page_title="FSNNCluster Lab", page_icon="🌀", layout="wide")
CLUSTER_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
TASK_LABELS = {"spiral": "Hard Spiral (2-D, static)", "rings": "Rings (2-D, static)",
               "xor12": "Streaming XOR-12 (parity)", "xor20": "Streaming XOR-20 (parity)",
               "digits": "Digits 8x8 (MNIST-like, static)"}


@st.cache_data(show_spinner=False)
def load_task(name, seed):
    return get_task(name, seed=seed)


@st.cache_data(show_spinner=False)
def geometry_cached(kind, m, k, cross, z, seed):
    pos, cid = make_geometry(kind, m, 4, seed=seed)
    A = build_graph(pos, cid, 4, k, cross, z)
    return pos, cid, A


def graph_figure(pos, cid, A):
    fig = go.Figure()
    ii, jj = np.nonzero(np.triu(A, 1))
    for label, color, want_cross in [("intra-cluster", "#bbbbbb", False),
                                     ("cross-cluster", "#ff7f0e", True)]:
        xs, ys = [], []
        for i, j in zip(ii, jj):
            if (cid[i] != cid[j]) == want_cross:
                xs += [pos[i, 0], pos[j, 0], None]
                ys += [pos[i, 1], pos[j, 1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=label,
                                 line=dict(color=color, width=1), hoverinfo="skip"))
    for c in np.unique(cid):
        sel = cid == c
        name = f"cluster {c}" + (" (input)" if c == 0 else " (readout)" if c == cid.max() else "")
        fig.add_trace(go.Scatter(
            x=pos[sel, 0], y=pos[sel, 1], mode="markers", name=name,
            marker=dict(size=9, color=CLUSTER_COLORS[c % 4],
                        line=dict(width=0.5, color="black")),
            text=[f"neuron {i}" for i in np.flatnonzero(sel)], hoverinfo="text+name"))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h"),
                      yaxis=dict(scaleanchor="x", scaleratio=1),
                      xaxis_title="x", yaxis_title="y")
    return fig


def history_figure(hist):
    ep = list(range(1, len(hist["loss"]) + 1))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=ep, y=hist["loss"], name="train loss"), secondary_y=False)
    fig.add_trace(go.Scatter(x=ep, y=np.array(hist["train_acc"]) * 100,
                             name="train acc %"), secondary_y=True)
    fig.add_trace(go.Scatter(x=ep, y=np.array(hist["test_acc"]) * 100,
                             name="test acc %"), secondary_y=True)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h"), xaxis_title="epoch")
    fig.update_yaxes(title_text="loss", secondary_y=False)
    fig.update_yaxes(title_text="accuracy %", range=[0, 100], secondary_y=True)
    return fig


def show_results(tr, task):
    h, model = tr["hist"], tr["model"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{100 * h['test_acc'][-1]:.2f}%")
    c2.metric("Train accuracy", f"{100 * h['train_acc'][-1]:.2f}%")
    c3.metric("Trainable params", f"{sum(p.numel() for p in model.parameters()):,}")
    c4.metric("Active connections", model.graph_info()["edges"]
              if hasattr(model, "graph_info") else "—")
    st.plotly_chart(history_figure(h), use_container_width=True)
    yte, pred, C = task["yte"].numpy(), tr["pred"], task["n_classes"]
    cm = np.zeros((C, C), int)
    np.add.at(cm, (yte, pred), 1)
    st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                              labels=dict(x="predicted", y="true", color="count")),
                    use_container_width=True)


# ----------------------------- sidebar -----------------------------
st.sidebar.title("🌀 FSNNCluster Lab")
task_name = st.sidebar.selectbox("Task", list(TASK_LABELS), format_func=TASK_LABELS.get)
geometry = st.sidebar.selectbox("Architecture / geometry", ["fibonacci", "random", "grid", "mlp"])
is_seq = task_name in ("xor12", "xor20")
is_mlp = geometry == "mlp"

st.sidebar.markdown("**Geometry & graph**")
m = st.sidebar.slider("Neurons per cluster", 4, 32, 16, disabled=is_mlp)
k = st.sidebar.slider("k (nearest neighbors)", 2, 10, 6, disabled=is_mlp)
cross = st.sidebar.slider("Cross-cluster edge ratio", 0.0, 0.60, 0.30, 0.05, disabled=is_mlp)
z = st.sidebar.slider("z_scale (cluster separation)", 0.1, 3.0, 1.0, 0.1, disabled=is_mlp)
st.sidebar.markdown("**Computation**")
steps = st.sidebar.slider("Recurrent steps (static tasks)", 2, 24, 8, disabled=is_seq or is_mlp)
epochs = st.sidebar.slider("Epochs", 5, 150, 40, 5)
lr = st.sidebar.select_slider("Learning rate", options=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2], value=3e-3)
seed = int(st.sidebar.number_input("Seed", 0, 9999, 0))

cfg = dict(task=task_name, geometry=geometry, m=m, k=k, cross=cross, z=z,
           steps=steps, epochs=epochs, lr=float(lr), seed=seed)
cfg_key = json.dumps(cfg, sort_keys=True)
task = load_task(task_name, seed)

st.title("🌀 FSNNCluster — a layer-free, geometry-wired recurrent network")
tab_geo, tab_data, tab_train, tab_dyn, tab_sweep, tab_runs = st.tabs(
    ["📐 Geometry & graph", "📊 Dataset", "🏋️ Train", "🧠 Dynamics",
     "🔁 Connectivity sweep", "📁 Saved runs"])

# ----------------------------- geometry -----------------------------
with tab_geo:
    if is_mlp:
        st.info("The Compact MLP baseline has no geometric graph — pick fibonacci / random / grid.")
    else:
        pos, cid, A = geometry_cached(geometry, m, k, cross, z, seed)
        s = graph_stats(A, cid)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Neurons", s["neurons"])
        c2.metric("Edges", s["edges"])
        c3.metric("Cross-cluster", f"{100 * s['cross_fraction']:.1f}%")
        c4.metric("Mean degree", f"{s['mean_degree']:.2f}")
        c5.metric("λ₂ (algebraic conn.)", f"{s['lambda2']:.4f}")
        col1, col2 = st.columns([3, 2])
        col1.plotly_chart(graph_figure(pos, cid, A), use_container_width=True)
        adj = px.imshow(A, color_continuous_scale="Blues",
                        labels=dict(x="neuron j", y="neuron i"))
        adj.update_layout(coloraxis_showscale=False, height=520,
                          margin=dict(l=10, r=10, t=30, b=10))
        col2.plotly_chart(adj, use_container_width=True)
        st.caption(f"Golden angle ≈ {np.degrees(GOLDEN_ANGLE):.3f}° · r = R·√(n/M) · "
                   "clusters rotated 90° · distance = √(dx²+dy²+(z_scale·d_cyclic)²) · "
                   "symmetrized kNN. Weights exist only where edges exist (W ⊙ A).")

# ----------------------------- dataset -----------------------------
with tab_data:
    Xtr, ytr = task["Xtr"], task["ytr"]
    if task["seq_len"] == 0 and task["input_dim"] == 2:
        df = pd.DataFrame({"x": Xtr[:, 0], "y": Xtr[:, 1], "class": ytr.numpy().astype(str)})
        st.plotly_chart(px.scatter(df, x="x", y="y", color="class", opacity=0.6,
                                   height=520), use_container_width=True)
    elif task["seq_len"] > 0:
        st.markdown("**Streaming XOR**: one bit (±1) per step; label = parity of the whole "
                    "stream. The network must *remember and accumulate* evidence over time.")
        i = st.number_input("Sample index", 0, len(Xtr) - 1, 0)
        bits = ((Xtr[i, :, 0].numpy() + 1) / 2).astype(int)
        fig = go.Figure(go.Bar(x=list(range(1, len(bits) + 1)), y=bits,
                               marker_color=["#1f77b4" if b else "#cccccc" for b in bits]))
        fig.update_layout(height=300, xaxis_title="time step", yaxis_title="bit",
                          yaxis=dict(tickvals=[0, 1]))
        st.plotly_chart(fig, use_container_width=True)
        st.write(f"Parity label: **{int(ytr[i])}** (sum of bits = {int(bits.sum())})")
        bal = np.bincount(ytr.numpy())
        st.caption(f"Class balance in train set: {bal.tolist()}")
    else:
        cols = st.columns(8)
        for j in range(8):
            cols[j].image(Xtr[j].numpy().reshape(8, 8), width=70, clamp=True,
                          caption=f"label {int(ytr[j])}")
        st.caption("sklearn digits (8×8) — an offline, lightweight MNIST-style task.")

# ----------------------------- training -----------------------------
with tab_train:
    st.markdown(f"**{TASK_LABELS[task_name]}** · architecture **{geometry}**"
                + (f" · {4 * m} neurons · {task['seq_len'] or steps} recurrent steps"
                   if not is_mlp else ""))
    if is_mlp and is_seq:
        st.caption("Protocol note (as in the article): the MLP sees the whole flattened "
                   "sequence at once; FSNN processes it as a stream — not an equal comparison.")
    if st.button("🚀 Train model", type="primary"):
        model = make_model(geometry, task, m, k, cross, z, steps, seed)
        prog = st.progress(0.0, text="starting…")
        live = st.empty()

        def cb(ep, n, h):
            prog.progress(ep / n, text=f"epoch {ep}/{n} · loss {h['loss'][-1]:.4f} "
                                       f"· test acc {100 * h['test_acc'][-1]:.2f}%")
            if ep == n or ep % max(1, n // 20) == 0:
                live.plotly_chart(history_figure(h), use_container_width=True, key=f"live_{ep}")

        hist = train_model(model, task, epochs, float(lr), seed=seed, progress_cb=cb)
        prog.empty(); live.empty()
        dev = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            pred = model(task["Xte"].to(dev)).argmax(-1).cpu().numpy()
        st.session_state["trained"] = {"cfg_key": cfg_key, "cfg": cfg,
                                       "model": model, "hist": hist, "pred": pred}
    tr = st.session_state.get("trained")
    if tr and tr["cfg_key"] == cfg_key:
        show_results(tr, task)
    elif tr:
        st.info("A model with a different configuration is in memory (see Dynamics tab). "
                "Retrain to match the current settings.")
    else:
        st.info("Press **Train model**. XOR tasks are hard — try 60–150 epochs.")

# ----------------------------- dynamics -----------------------------
with tab_dyn:
    tr = st.session_state.get("trained")
    if not tr:
        st.info("Train a model first (Train tab).")
    elif tr["cfg"]["geometry"] == "mlp":
        st.info("The MLP baseline has no recurrent states to visualize.")
    else:
        model = tr["model"]; model.eval()
        dev = next(model.parameters()).device
        i = st.slider("Test sample", 0, len(task["Xte"]) - 1, 0)
        with torch.no_grad():
            logits, states = model(task["Xte"][i:i + 1].to(dev), return_states=True)
        S = states[0].cpu().numpy()                                   # (T, N)
        pred, true = int(logits.argmax(-1)), int(task["yte"][i])
        st.markdown(f"Prediction: **{pred}** · Ground truth: **{true}** "
                    f"{'✅' if pred == true else '❌'}")
        heat = go.Figure(go.Heatmap(z=S.T, colorscale="RdBu", zmid=0))
        for b in range(1, model.n_clusters):
            heat.add_hline(y=b * model.n_per_cluster - 0.5,
                           line_dash="dot", line_color="black")
        heat.update_layout(height=430, xaxis_title="recurrent step t",
                           yaxis_title="neuron (clusters 0 → 3, top → bottom)",
                           margin=dict(l=10, r=10, t=30, b=10))
        heat.update_yaxes(autorange="reversed")
        st.plotly_chart(heat, use_container_width=True)
        col1, col2 = st.columns(2)
        g = model.gamma.detach().cpu().numpy()
        cid_np = model.cid.cpu().numpy()
        dfg = pd.DataFrame({"neuron": np.arange(len(g)), "gamma": g,
                            "cluster": [f"cluster {c}" for c in cid_np]})
        col1.plotly_chart(px.bar(dfg, x="neuron", y="gamma", color="cluster",
                                 color_discrete_sequence=CLUSTER_COLORS, range_y=[0, 1],
                                 title="Learned state-retention γ per neuron"),
                          use_container_width=True)
        d = np.linalg.norm(np.diff(S, axis=0), axis=1)
        col2.plotly_chart(px.line(x=np.arange(1, len(d) + 1), y=d, markers=True,
                                  labels={"x": "step", "y": "||h_t − h_(t−1)||"},
                                  title="State change per step (→0 = fixed point, RQ11)"),
                          use_container_width=True)
        with st.expander("Effective weight matrix W ⊙ A"):
            Weff = (model.W * model.A).detach().cpu().numpy()
            st.plotly_chart(px.imshow(Weff, color_continuous_scale="RdBu", zmid=0,
                                      labels=dict(x="from neuron", y="to neuron")),
                            use_container_width=True)
        st.caption("γ near 0 → strong memory; γ near 1 → fast updating. "
                   "Only geometrically connected entries of W are nonzero.")

# ----------------------------- sweep -----------------------------
with tab_sweep:
    st.markdown("Reproduces the article's **connectivity paradox**: more cross-cluster "
                "edges ≠ better computation. (Always uses the Fibonacci geometry; "
                "task/size/lr come from the sidebar.)")
    ratios = st.multiselect("Cross-cluster ratios", [0.0, 0.05, 0.15, 0.30, 0.50, 0.60],
                            default=[0.05, 0.15, 0.30, 0.50])
    sw_epochs = st.slider("Epochs per config", 5, 100, 25, 5)
    if st.button("Run sweep") and ratios:
        rows = []
        prog = st.progress(0.0)
        for j, r in enumerate(sorted(ratios)):
            model = make_model("fibonacci", task, m, k, float(r), z, steps, seed)
            info = model.graph_info()
            h = train_model(model, task, sw_epochs, float(lr), seed=seed)
            rows.append({"cross_ratio": r, "lambda2": info["lambda2"],
                         "edges": info["edges"], "cross_frac": info["cross_fraction"],
                         "test_acc": 100 * h["test_acc"][-1]})
            prog.progress((j + 1) / len(ratios),
                          text=f"ratio {r:.0%} done — acc {rows[-1]['test_acc']:.2f}%")
        st.session_state["sweep"] = rows
    rows = st.session_state.get("sweep")
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=df.cross_ratio, y=df.test_acc, name="test acc %",
                             marker_color="#1f77b4"), secondary_y=False)
        fig.add_trace(go.Scatter(x=df.cross_ratio, y=df.lambda2, name="λ₂",
                                 mode="lines+markers", line_color="#d62728"), secondary_y=True)
        fig.update_layout(height=420, xaxis_title="cross-cluster edge ratio",
                          legend=dict(orientation="h"))
        fig.update_yaxes(title_text="test accuracy (%)", range=[0, 100], secondary_y=False)
        fig.update_yaxes(title_text="algebraic connectivity λ₂", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Like the article: correlation between λ₂ and accuracy is an "
                   "observation, not a proven causal link.")

# ----------------------------- saved runs -----------------------------
with tab_runs:
    files = sorted(RUNS.glob("*.json"), reverse=True) if RUNS.exists() else []
    if not files:
        st.info("No saved runs yet — create some with train.py (CLI).")
    for f in files[:10]:
        data = json.loads(f.read_text())
        with st.expander(f.name):
            st.json({k: v for k, v in data.items() if k not in ("history", "rows")})
            if "history" in data:
                st.plotly_chart(history_figure(data["history"]),
                                use_container_width=True, key=f"h_{f.name}")
            if "rows" in data:
                st.dataframe(pd.DataFrame(data["rows"]), use_container_width=True)

st.caption("Based on “What If Neural Networks Didn’t Need Layers? I Built One Around a "
           "Fibonacci Spiral” (C. A. Hamonangan). Reference repo: "
           "github.com/christopherhamonangan/FSNN")
