"""Runnable experiments for the article's 20 open research questions.

    python experiments_rq.py --rq 1 2 3 --task spiral --epochs 25
    python experiments_rq.py --rq all --epochs 20
Results are printed and saved as CSV under runs/rq/.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from fsnn_data import get_task, make_streaming_xor
from fsnn_model import make_model
from train import evaluate

OUT = Path(__file__).parent / "runs" / "rq"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------- utilities
def fit(model, task, epochs, lr=3e-3, batch_size=128, chunk=0, seed=0,
        rewire_every=0, rewire_mode="none"):
    torch.manual_seed(seed)
    model.to(DEVICE)
    if isinstance(getattr(model, "pos", None), nn.Parameter):
        base = [p for n, p in model.named_parameters() if n != "pos"]
        opt = torch.optim.Adam([{"params": base}, {"params": [model.pos], "lr": lr * 0.3}])
    else:
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xtr, ytr = task["Xtr"], task["ytr"]
    hist = {"test_acc": []}
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr[idx].to(DEVICE), ytr[idx].to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb, chunk_size=chunk), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if rewire_every and ep % rewire_every == 0:
            if rewire_mode == "geometry":
                model.rebuild_graph()
            elif rewire_mode == "weights":
                rewire_by_weights(model)
        hist["test_acc"].append(evaluate(model, task["Xte"], task["yte"], DEVICE))
    return hist


def rewire_by_weights(model):
    """RQ5: keep intra-cluster edges, replace cross edges by top-|W| pairs."""
    A = model.A.detach().cpu().numpy().copy()
    cid = model.cid.cpu().numpy(); N = len(cid)
    cross = cid[:, None] != cid[None, :]
    A[cross] = 0
    Wabs = model.W.detach().abs().cpu().numpy()
    iu, ju = np.triu_indices(N, 1)
    scores = np.where(cross[iu, ju], Wabs[iu, ju], -1.0)
    sel = np.argsort(scores)[::-1][:model._n_cross]
    A[iu[sel], ju[sel]] = 1
    A[ju[sel], iu[sel]] = 1
    model.A.copy_(torch.from_numpy(A.astype(np.float32)))


def impulse_response(model, steps=16):
    """RQ7: single pulse into cluster 0 at t=0, then track per-cluster energy."""
    model.eval()
    D = model.in_proj.in_features
    x = torch.zeros(1, steps, D); x[0, 0, :] = 1.0
    with torch.no_grad():
        _, states = model(x.to(DEVICE), return_states=True)
    S = states[0].cpu().numpy()
    cid = model.cid.cpu().numpy()
    rows = []
    for t in range(steps):
        for c in range(model.n_clusters):
            rows.append({"step": t, "cluster": c,
                         "energy": float(np.abs(S[t, cid == c]).mean())})
    return pd.DataFrame(rows)


def final_states(model, X, max_n=1000):
    model.eval()
    with torch.no_grad():
        _, S = model(X[:max_n].to(DEVICE), return_states=True)
    return S[:, -1].cpu().numpy()


def convergence_steps(model, task, eps=1e-3):
    model.eval()
    with torch.no_grad():
        _, S = model(task["Xte"][:8].to(DEVICE), return_states=True)
    d = torch.linalg.norm(S[:, 1:] - S[:, :-1], dim=-1).mean(0).cpu().numpy()
    hit = np.flatnonzero(d < eps)
    return int(hit[0]) + 1 if len(hit) else len(d) + 1


def xor_task(length, n=3200, seed=0):
    X, y = make_streaming_xor(n, length, seed)
    tr = int(0.75 * n)
    return {"Xtr": torch.from_numpy(X[:tr]), "ytr": torch.from_numpy(y[:tr]),
            "Xte": torch.from_numpy(X[tr:]), "yte": torch.from_numpy(y[tr:]),
            "input_dim": 1, "n_classes": 2, "seq_len": length}


def delayed_recall_task(delay, n=3000, seed=0):
    """RQ12: cue ±1 at t=0, then silence; label = cue identity."""
    rng = np.random.default_rng(seed)
    T = delay + 1
    cue = rng.integers(0, 2, n)
    X = np.zeros((n, T, 2), np.float32)
    X[:, 0, 0] = cue * 2 - 1
    X[:, 0, 1] = 1.0
    p = rng.permutation(n); tr = int(0.75 * n)
    return {"Xtr": torch.from_numpy(X[p[:tr]]), "ytr": torch.from_numpy(cue[p[:tr]]),
            "Xte": torch.from_numpy(X[p[tr:]]), "yte": torch.from_numpy(cue[p[tr:]]),
            "input_dim": 2, "n_classes": 2, "seq_len": T}


# ----------------------------------------------------------------- experiments
def rq1_geometry(task="spiral", epochs=25, m=16, seed=0, **_):
    """RQ1 — alternative geometric distributions."""
    rows, td = [], get_task(task, seed=seed)
    for g in ["fibonacci", "random", "grid", "hex", "ring"]:
        t0 = time.time()
        model = make_model(g, td, m, seed=seed)
        info = model.graph_info()
        h = fit(model, td, epochs, seed=seed)
        rows.append({"geometry": g, "test_acc": round(100 * h["test_acc"][-1], 2),
                     "edges": info["edges"], "lambda2": round(info["lambda2"], 4),
                     "sec": round(time.time() - t0, 1)})
    return pd.DataFrame(rows)


def rq2_clusters(task="xor12", epochs=25, m=16, seed=0, **_):
    """RQ2 — number of clusters (64 neurons fixed)."""
    rows = []
    for C in [1, 2, 4, 8]:
        td = get_task(task, seed=seed)
        model = make_model("fibonacci", td, 64 // C, seed=seed, n_clusters=C)
        info = model.graph_info()
        h = fit(model, td, epochs, seed=seed)
        rows.append({"n_clusters": C, "per_cluster": 64 // C,
                     "test_acc": round(100 * h["test_acc"][-1], 2),
                     "lambda2": round(info["lambda2"], 4)})
    return pd.DataFrame(rows)


def rq3_rotation(task="xor12", epochs=25, m=16, seed=0, **_):
    """RQ3 — angular offset between clusters."""
    rows, td = [], get_task(task, seed=seed)
    for deg in [0, 45, 90, 135]:
        model = make_model("fibonacci", td, m, seed=seed, rot_offset=np.radians(deg))
        info = model.graph_info()
        h = fit(model, td, epochs, seed=seed)
        rows.append({"rot_deg": deg, "cross_fraction": round(info["cross_fraction"], 3),
                     "lambda2": round(info["lambda2"], 4),
                     "test_acc": round(100 * h["test_acc"][-1], 2)})
    return pd.DataFrame(rows)


def rq4_graph_construction(task="spiral", epochs=25, m=16, seed=0, **_):
    """RQ4 — kNN vs radius-based vs directed construction."""
    rows, td = [], get_task(task, seed=seed)
    for name, kw in [("kNN k=6", {}), ("radius (auto)", {"method": "radius"}),
                     ("kNN directed", {"directed": True})]:
        model = make_model("fibonacci", td, m, seed=seed, **kw)
        info = model.graph_info()
        h = fit(model, td, epochs, seed=seed)
        rows.append({"construction": name, "edges": info["edges"],
                     "lambda2": round(info["lambda2"], 4),
                     "test_acc": round(100 * h["test_acc"][-1], 2)})
    return pd.DataFrame(rows)


def rq5_dynamic_connectivity(task="xor12", epochs=30, m=16, seed=0, **_):
    """RQ5 — rewiring the graph during training."""
    rows, td = [], get_task(task, seed=seed)
    for name, ev, mode in [("static", 0, "none"),
                           ("rewire by weights /5ep", 5, "weights"),
                           ("rewire by geometry /5ep", 5, "geometry")]:
        model = make_model("fibonacci", td, m, seed=seed,
                           learn_geometry=(mode == "geometry"))
        h = fit(model, td, epochs, seed=seed, rewire_every=ev, rewire_mode=mode)
        rows.append({"variant": name, "test_acc": round(100 * h["test_acc"][-1], 2)})
    return pd.DataFrame(rows)


def rq6_cross_distribution(task="xor12", epochs=25, m=16, seed=0, **_):
    """RQ6 — same cross ratio (30%), different edge distributions."""
    rows, td = [], get_task(task, seed=seed)
    for mode in ["shortest", "uniform", "adjacent"]:
        model = make_model("fibonacci", td, m, seed=seed, cross_mode=mode)
        info = model.graph_info()
        h = fit(model, td, epochs, seed=seed)
        rows.append({"cross_mode": mode, "cross_fraction": round(info["cross_fraction"], 3),
                     "lambda2": round(info["lambda2"], 4),
                     "test_acc": round(100 * h["test_acc"][-1], 2)})
    return pd.DataFrame(rows)


def rq7_propagation(task="spiral", epochs=25, m=16, seed=0, **_):
    """RQ7 — how fast does a pulse reach the readout cluster?"""
    rows, td = [], get_task(task, seed=seed)
    for cross in [0.05, 0.15, 0.30, 0.50]:
        model = make_model("fibonacci", td, m, cross_ratio=cross, seed=seed)
        fit(model, td, epochs, seed=seed)
        e = impulse_response(model, steps=20)
        last = e[e.cluster == model.n_clusters - 1]
        thr = 0.05 * e.energy.max()
        hit = last[last.energy > thr]
        rows.append({"cross_ratio": cross,
                     "arrival_step": int(hit.step.min()) if len(hit) else 20,
                     "lambda2": round(model.graph_info()["lambda2"], 4)})
    return pd.DataFrame(rows)


def rq8_update_functions(task="spiral", epochs=20, m=16, seed=0, **_):
    """RQ8 — activation x normalization grid."""
    rows, td = [], get_task(task, seed=seed)
    for act in ["tanh", "gelu", "sigmoid"]:
        for nrm in ["layer", "rms", "none"]:
            model = make_model("fibonacci", td, m, seed=seed, activation=act, norm=nrm)
            h = fit(model, td, epochs, seed=seed)
            rows.append({"activation": act, "norm": nrm,
                         "test_acc": round(100 * h["test_acc"][-1], 2)})
    return pd.DataFrame(rows)


def rq9_gamma_modes(task="xor12", epochs=25, m=16, seed=0, **_):
    """RQ9 — global / per-cluster / per-neuron / adaptive γ."""
    rows, td = [], get_task(task, seed=seed)
    for mode in ["global", "cluster", "neuron", "adaptive"]:
        model = make_model("fibonacci", td, m, seed=seed, gamma_mode=mode)
        h = fit(model, td, epochs, seed=seed)
        gm = float(model._static_gamma().mean()) if mode != "adaptive" else float("nan")
        rows.append({"gamma_mode": mode, "gamma_mean": round(gm, 3) if mode != "adaptive" else None,
                     "test_acc": round(100 * h["test_acc"][-1], 2)})
    return pd.DataFrame(rows)


def rq10_specialization(task="spiral", epochs=30, m=16, seed=0, **_):
    """RQ10/RQ16 — per-cluster activation statistics + linear-probe accuracy."""
    from sklearn.linear_model import LogisticRegression
    td = get_task(task, seed=seed)
    model = make_model("fibonacci", td, m, seed=seed)
    fit(model, td, epochs, seed=seed)
    S_tr = final_states(model, td["Xtr"]); S_te = final_states(model, td["Xte"])
    y_tr, y_te = td["ytr"].numpy(), td["yte"].numpy()
    cid = model.cid.cpu().numpy()
    rows = []
    for c in range(model.n_clusters):
        Xc_tr, Xc_te = S_tr[:, cid == c], S_te[:, cid == c]
        probe = LogisticRegression(max_iter=800).fit(Xc_tr, y_tr)
        rows.append({"cluster": c,
                     "probe_acc": round(100 * probe.score(Xc_te, y_te), 2),
                     "mean_abs_act": round(float(np.abs(S_te[:, cid == c]).mean()), 4),
                     "std_act": round(float(S_te[:, cid == c].std()), 4)})
    return pd.DataFrame(rows)


def rq11_stability(task="spiral", epochs=25, m=16, seed=0, **_):
    """RQ11 — spectral radius and convergence vs connectivity."""
    rows, td = [], get_task(task, seed=seed)
    for cross in [0.05, 0.15, 0.30, 0.50]:
        model = make_model("fibonacci", td, m, cross_ratio=cross, seed=seed)
        Weff0 = (model.W * model.A).detach().numpy()
        rho0 = float(np.abs(np.linalg.eigvals(Weff0)).max())
        h = fit(model, td, epochs, seed=seed)
        Weff = (model.W * model.A).detach().cpu().numpy()
        rho1 = float(np.abs(np.linalg.eigvals(Weff)).max())
        rows.append({"cross_ratio": cross,
                     "rho_init": round(rho0, 3), "rho_final": round(rho1, 3),
                     "conv_steps": convergence_steps(model, td),
                     "lambda2": round(model.graph_info()["lambda2"], 4),
                     "test_acc": round(100 * h["test_acc"][-1], 2)})
    return pd.DataFrame(rows)


def rq12_memory(epochs=30, m=16, seed=0, **_):
    """RQ12 — delayed recall and XOR length sweeps."""
    rows = []
    for delay in [2, 4, 6, 8, 12, 16]:
        td = delayed_recall_task(delay, seed=seed)
        model = make_model("fibonacci", td, m, seed=seed)
        h = fit(model, td, epochs, seed=seed)
        rows.append({"task_type": "delayed_recall", "length": delay,
                     "test_acc": round(100 * h["test_acc"][-1], 2)})
    for L in [8, 12, 16, 20, 24]:
        td = xor_task(L, seed=seed)
        model = make_model("fibonacci", td, m, seed=seed)
        h = fit(model, td, epochs, seed=seed)
        rows.append({"task_type": "xor", "length": L,
                     "test_acc": round(100 * h["test_acc"][-1], 2)})
    return pd.DataFrame(rows)


def rq13_learning_algorithms(task="xor20", epochs=30, m=16, seed=0, **_):
    """RQ13 — full BPTT vs truncated BPTT."""
    rows, td = [], get_task(task, seed=seed)
    for label, chunk in [("full BPTT", 0), ("TBPTT chunk=8", 8), ("TBPTT chunk=4", 4)]:
        model = make_model("fibonacci", td, m, seed=seed)
        t0 = time.time()
        h = fit(model, td, epochs, seed=seed, chunk=chunk)
        rows.append({"algorithm": label,
                     "test_acc": round(100 * h["test_acc"][-1], 2),
                     "sec": round(time.time() - t0, 1)})
    return pd.DataFrame(rows)


def rq14_heterogeneity(task="spiral", epochs=25, m=16, seed=0, **_):
    """RQ14 — heterogeneous weight initialization by geometry/degree."""
    rows, td = [], get_task(task, seed=seed)
    for scheme in ["uniform", "cluster_gradient", "degree_scaled"]:
        model = make_model("fibonacci", td, m, seed=seed)
        if scheme == "cluster_gradient":
            scale = 1.0 + model.cid.numpy() / max(model.n_clusters - 1, 1)
            model.W.data *= torch.from_numpy(scale[:, None].astype(np.float32))
        elif scheme == "degree_scaled":
            deg = model.A.sum(1).numpy()
            model.W.data *= torch.from_numpy((1.0 / np.sqrt(deg + 1e-6))[:, None].astype(np.float32))
        h = fit(model, td, epochs, seed=seed)
        rows.append({"scheme": scheme, "test_acc": round(100 * h["test_acc"][-1], 2)})
    return pd.DataFrame(rows)


def rq15_learnable_geometry(task="spiral", epochs=30, m=16, seed=0, **_):
    """RQ15 — adapting neuron positions during training."""
    rows, td = [], get_task(task, seed=seed)
    model = make_model("fibonacci", td, m, seed=seed)
    h = fit(model, td, epochs, seed=seed)
    rows.append({"variant": "fixed geometry", "drift": 0.0,
                 "test_acc": round(100 * h["test_acc"][-1], 2)})
    model = make_model("fibonacci", td, m, seed=seed, learn_geometry=True)
    pos0 = model.pos.detach().clone()
    h = fit(model, td, epochs, seed=seed, rewire_every=5, rewire_mode="geometry")
    drift = float((model.pos.detach() - pos0).norm())
    rows.append({"variant": "learnable geometry", "drift": round(drift, 4),
                 "test_acc": round(100 * h["test_acc"][-1], 2)})
    return pd.DataFrame(rows)


def rq16_representations(task="spiral", epochs=30, m=16, seed=0, **_):
    """RQ16 — PCA of readout-cluster states, colored by class."""
    from sklearn.decomposition import PCA
    td = get_task(task, seed=seed)
    model = make_model("fibonacci", td, m, seed=seed)
    fit(model, td, epochs, seed=seed)
    S = final_states(model, td["Xte"])
    S3 = S[:, model.cid.cpu().numpy() == model.n_clusters - 1]
    p = PCA(2).fit_transform(S3)
    y = td["yte"].numpy()[:len(p)]
    return pd.DataFrame({"pc1": p[:, 0], "pc2": p[:, 1],
                         "class": y.astype(str), "cluster": "readout"})


def rq17_scalability(task="spiral", epochs=3, m=16, seed=0, **_):
    """RQ17 — scaling neuron count (timing over a few epochs)."""
    rows = []
    for mm in [8, 16, 32, 48]:
        td = get_task(task, seed=seed)
        model = make_model("fibonacci", td, mm, seed=seed)
        t0 = time.time()
        h = fit(model, td, epochs, seed=seed)
        rows.append({"per_cluster": mm, "neurons": 4 * mm,
                     "params": sum(p.numel() for p in model.parameters()),
                     "sec_per_epoch": round((time.time() - t0) / epochs, 2),
                     "test_acc_few_epochs": round(100 * h["test_acc"][-1], 2)})
    return pd.DataFrame(rows)


def rq18_transfer(epochs=25, m=16, seed=0, **_):
    """RQ18 — cross-task generalization (train on A, test on B)."""
    rows = []
    for a, b in [("spiral", "rings"), ("rings", "spiral"), ("xor12", "xor20")]:
        ta, tb = get_task(a, seed=seed), get_task(b, seed=seed)
        model = make_model("fibonacci", ta, m, seed=seed)
        fit(model, ta, epochs, seed=seed)
        transfer = 100 * evaluate(model, tb["Xte"], tb["yte"], DEVICE)
        direct = make_model("fibonacci", tb, m, seed=seed)
        hd = fit(direct, tb, epochs, seed=seed)
        rows.append({"train_task": a, "test_task": b,
                     "transfer_acc": round(transfer, 2),
                     "direct_acc": round(100 * hd["test_acc"][-1], 2),
                     "drop": round(100 * hd["test_acc"][-1] - transfer, 2)})
    return pd.DataFrame(rows)


def rq19_hybrid(**_):
    """RQ19 — hybrid architectures (design sketches; not trained here)."""
    return pd.DataFrame([
        {"hybrid": "CNN encoder → FSNN readout",
         "protocol": "freeze/finetune small CNN features (8x8), inject into cluster 0"},
        {"hybrid": "Transformer encoder → FSNN decoder",
         "protocol": "self-attention context tokens streamed into cluster 0 per step"},
        {"hybrid": "GNN message passing on FSNN graph",
         "protocol": "replace recurrence with K-hop GNN layers on the same geometric graph"},
        {"hybrid": "FSNN as reservoir + linear head",
         "protocol": "untrained FSNN states + ridge regression readout"}])


def rq20_sparse(reps=30, seed=0, **_):
    """RQ20 — dense masked matmul vs sparse matmul (CPU benchmark)."""
    from fsnn_geometry import make_geometry, build_graph
    rows = []
    B = 64
    for N in [64, 256, 1024]:
        pos, cid = make_geometry("random", N // 4, 4, seed=seed)
        A = build_graph(pos, cid, 4, k=6, cross_ratio=0.30, seed=seed)
        W = torch.randn(N, N)
        idx = torch.from_numpy(np.vstack(np.nonzero(A)))
        As = torch.sparse_coo_tensor(idx, W[np.nonzero(A)], (N, N)).coalesce()
        Wd = W * torch.from_numpy(A)
        h = torch.randn(B, N)
        for _ in range(3):
            h @ Wd.t(); torch.sparse.mm(As, h.t())
        t0 = time.perf_counter()
        for _ in range(reps):
            h @ Wd.t()
        td_ = (time.perf_counter() - t0) / reps * 1e3
        t0 = time.perf_counter()
        for _ in range(reps):
            torch.sparse.mm(As, h.t())
        ts_ = (time.perf_counter() - t0) / reps * 1e3
        rows.append({"N": N, "sparsity": round(1 - float(A.mean()), 4),
                     "dense_ms": round(td_, 3), "sparse_ms": round(ts_, 3),
                     "speedup": round(td_ / max(ts_, 1e-9), 2)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- registry/CLI
RQS = {
    1: ("Geometric distribution", "Fibonacci vs random/grid/hex/ring: accuracy, topology, cost.", rq1_geometry),
    2: ("Number of clusters", "C ∈ {1,2,4,8} with 64 neurons fixed.", rq2_clusters),
    3: ("Rotational configuration", "Cluster angular offsets {0°,45°,90°,135°}.", rq3_rotation),
    4: ("Graph construction", "kNN vs radius-based vs directed graphs.", rq4_graph_construction),
    5: ("Dynamic connectivity", "Periodic rewiring by weights or geometry during training.", rq5_dynamic_connectivity),
    6: ("Cross-edge distribution", "shortest vs uniform vs adjacent-only cross edges (fixed ratio).", rq6_cross_distribution),
    7: ("Information propagation", "Pulse arrival step at readout cluster vs connectivity.", rq7_propagation),
    8: ("Recurrent update functions", "Activation × normalization grid.", rq8_update_functions),
    9: ("Adaptive state retention", "γ: global / per-cluster / per-neuron / adaptive.", rq9_gamma_modes),
    10: ("Cluster specialization", "Per-cluster activation stats + linear probes.", rq10_specialization),
    11: ("Stability & convergence", "ρ(W⊙A), convergence steps, λ₂ vs connectivity.", rq11_stability),
    12: ("Temporal memory capacity", "Delayed recall delays + XOR length sweep.", rq12_memory),
    13: ("Learning algorithms", "Full BPTT vs truncated BPTT.", rq13_learning_algorithms),
    14: ("Parameter heterogeneity", "Geometry/degree-dependent weight initialization.", rq14_heterogeneity),
    15: ("Learnable geometry", "Trainable neuron positions + periodic rebuild.", rq15_learnable_geometry),
    16: ("Internal representations", "PCA of readout-cluster states.", rq16_representations),
    17: ("Scalability", "Neuron count vs params/time/accuracy.", rq17_scalability),
    18: ("Cross-task generalization", "Train on A, test on B.", rq18_transfer),
    19: ("Hybrid architectures", "Design sketches (not trained).", rq19_hybrid),
    20: ("Hardware efficiency", "Dense vs sparse matmul timing.", rq20_sparse),
}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rq", nargs="+", required=True, help="RQ ids, e.g. --rq 1 2 3 or --rq all")
    p.add_argument("--task", default="spiral")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--m", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    sel = list(RQS) if "all" in a.rq else [int(x) for x in a.rq]
    OUT.mkdir(parents=True, exist_ok=True)
    for i in sel:
        title, _, fn = RQS[i]
        print(f"\n=== RQ{i} — {title} ===")
        df = fn(task=a.task, epochs=a.epochs, m=a.m, seed=a.seed)
        print(df.to_string(index=False))
        path = OUT / f"rq{i}_{a.task}.csv"
        df.to_csv(path, index=False)
        print(f"saved -> {path}")


if __name__ == "__main__":
    main()
