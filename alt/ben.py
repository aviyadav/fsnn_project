import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from fsnn_cluster import FSNNCluster
from mlp import CompactMLP
from baselines import RandomGeometricNN, GridLatticeNN


# =========================================================
# 1. Dataset Generators
# =========================================================
def make_hard_spiral(n_train=180, n_test=420, noise=0.45, turns=3.0, seed=42):
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test
    n = n_total // 2
    t = np.sqrt(rng.uniform(0.0, 1.0, n)) * turns * np.pi
    x1 = np.stack([t * np.cos(t), t * np.sin(t)], axis=1) + rng.normal(0, noise, (n, 2))
    x2 = np.stack([-t * np.cos(t), -t * np.sin(t)], axis=1) + rng.normal(0, noise, (n, 2))
    X = np.vstack([x1, x2]).astype(np.float32)
    X = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
    y = np.concatenate([np.zeros(n), np.ones(n)]).astype(np.int64)
    perm = rng.permutation(n_total)
    X, y = X[perm], y[perm]
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def make_concentric_rings(n_train=240, n_test=360, noise=0.14, seed=42):
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test
    per_class = n_total // 3
    radii = [0.4, 1.0, 1.6]
    Xs, ys = [], []
    for c, rad in enumerate(radii):
        theta = rng.uniform(0, 2 * np.pi, per_class)
        r = rad + rng.normal(0, noise, per_class)
        Xs.append(np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1))
        ys.append(np.full(per_class, c, dtype=np.int64))
    X = np.vstack(Xs).astype(np.float32)
    X = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def make_streaming_xor(n_train=400, n_test=200, seq_len=12, seed=42):
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test
    bits = rng.integers(0, 2, size=(n_total, seq_len)).astype(np.float32)
    X_seq = (bits * 2.0 - 1.0)[..., None]
    y = np.bitwise_xor(bits[:, 0].astype(np.int64), bits[:, -1].astype(np.int64))
    return X_seq[:n_train], y[:n_train], X_seq[n_train:], y[n_train:]


# =========================================================
# 2. Helper: Streaming Runner & Audit
# =========================================================
def run_streaming(model, x_seq: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "forward_sequence"):
        return model.forward_sequence(x_seq)
    if hasattr(model, "A_np"):
        B, seq_len, _ = x_seq.shape
        h = torch.zeros(B, model.N, device=x_seq.device)
        W_eff = model.W * model.A
        gamma = torch.sigmoid(model.gamma_logit)
        for t in range(seq_len):
            u = torch.zeros(B, model.N, device=x_seq.device)
            u[:, model.input_idx] = model.in_proj(x_seq[:, t, :])
            msg = torch.matmul(h, W_eff.T) + model.bias + u
            h_new = torch.tanh(model.norm(msg))
            h = (1.0 - gamma) * h + gamma * h_new
        return model.out_proj(h[:, model.readout_idx])
    return model(x_seq.reshape(x_seq.size(0), -1))


def count_effective_params(model) -> int:
    tot = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if hasattr(model, "A_np"):
        active_edges = int(np.sum(model.A_np))
        return tot - (model.N * model.N) + active_edges
    return tot


def structural_audit(model):
    A = model.A_np
    N = A.shape[0]
    deg = np.sum(A, axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    D = np.diag(inv_sqrt)
    L = np.eye(N) - D @ A @ D
    spectral_gap = float(np.linalg.eigvalsh(L)[1])

    P = D @ A @ D
    center = int(np.argmin(model.layout["r"]))
    h = np.zeros(N, dtype=np.float32)
    h[center] = 1.0
    spread_90 = None
    for t in range(1, 21):
        h = P @ h
        if np.mean(np.abs(h) > 1e-4) >= 0.90 and spread_90 is None:
            spread_90 = t
    return spectral_gap, spread_90, float(np.mean(deg))


def train_eval_once(model, X_tr, y_tr, X_te, y_te, epochs=60, lr=2e-3, streaming=False):
    ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))
    loader = DataLoader(ds, batch_size=32, shuffle=True)
    X_test, y_test = torch.tensor(X_te), torch.tensor(y_te)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            out = run_streaming(model, xb) if streaming else model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    dt = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        logits = run_streaming(model, X_test) if streaming else model(X_test)
        test_loss = criterion(logits, y_test).item()
        acc = (logits.argmax(dim=1) == y_test).float().mean().item() * 100.0
    return acc, test_loss, dt


def build_models(in_dim, out_dim, seed=42, mlp_in_dim=None):
    return {
        "FSNNCluster (4x16, 15%)": FSNNCluster(
            n_clusters=4, neurons_per_cluster=16, in_dim=in_dim, out_dim=out_dim,
            T=8, k_nn=6, target_cross_ratio=0.15, use_kernel=False, gamma_mode="learnable",
        ),
        "Random Geo (N=64)": RandomGeometricNN(
            N=64, in_dim=in_dim, out_dim=out_dim, io_size=16, T=8, k_nn=6, seed=seed,
        ),
        "Grid Lattice (N=64)": GridLatticeNN(
            N=64, in_dim=in_dim, out_dim=out_dim, io_size=16, T=8, k_nn=6,
        ),
        "CompactMLP (hidden=48)": CompactMLP(
            in_dim=mlp_in_dim or in_dim, hidden_dim=48, out_dim=out_dim, num_hidden_layers=2,
        ),
    }


def main():
    seeds = [42, 123, 999]

    # ---------------------------------------------------------
    # 1. AUDIT AUTO-SCALING z_scale & GRAPH STRUCTURE
    # ---------------------------------------------------------
    print("=== 1. AUDIT AUTO-SCALING FSNNCluster (target_cross_ratio=15%) ===")
    for n_per_c in (16, 25, 36):
        m = FSNNCluster(n_clusters=4, neurons_per_cluster=n_per_c, in_dim=2, out_dim=2, k_nn=6, target_cross_ratio=0.15)
        gap, spread, avg_deg = structural_audit(m)
        eff_p = count_effective_params(m)
        print(
            f"  4x{n_per_c:2d} (N={m.N:3d}) | z_scale: {m.used_z_scale:.3f} | "
            f"Cross: {m.cross_edge_ratio*100:4.1f}% | Edges: {m.num_edges:3d} (deg {avg_deg:3.1f}) | "
            f"λ2: {gap:.4f} | Spread: {spread} | Eff Params: {eff_p}"
        )

    # ---------------------------------------------------------
    # 2. BENCHMARK 4 TASKS
    # ---------------------------------------------------------
    tasks = [
        ("A. Hard 2D Spiral (Noise 0.45)",         2, 2, 60, False, None, lambda s: make_hard_spiral(seed=s)),
        ("B. 3-Class Concentric Rings",            2, 3, 60, False, None, lambda s: make_concentric_rings(seed=s)),
        ("C. Streaming Delayed XOR (len=12)",      1, 2, 50, True,  12,   lambda s: make_streaming_xor(seq_len=12, seed=s)),
        ("D. Long Streaming Delayed XOR (len=20)", 1, 2, 60, True,  20,   lambda s: make_streaming_xor(seq_len=20, seed=s)),
    ]

    for task_name, in_dim, out_dim, epochs, streaming, mlp_in, data_fn in tasks:
        print(f"\n=== 2. {task_name} ({epochs} Epochs, {len(seeds)} Seeds) ===")
        sample = build_models(in_dim, out_dim, seed=42, mlp_in_dim=mlp_in)
        res = {k: {"acc": [], "loss": [], "time": []} for k in sample.keys()}

        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            X_tr, y_tr, X_te, y_te = data_fn(s)
            models = build_models(in_dim, out_dim, seed=s, mlp_in_dim=mlp_in)
            for name, m in models.items():
                acc, loss, dt = train_eval_once(m, X_tr, y_tr, X_te, y_te, epochs=epochs, lr=2e-3, streaming=streaming)
                res[name]["acc"].append(acc)
                res[name]["loss"].append(loss)
                res[name]["time"].append(dt)

        for name, r in res.items():
            eff_p = count_effective_params(sample[name])
            print(
                f"  {name:24s} | Params: {eff_p:5d} | "
                f"Acc: {np.mean(r['acc']):6.2f}% ± {np.std(r['acc']):4.2f}% | "
                f"Loss: {np.mean(r['loss']):.4f} | Time: {np.mean(r['time']):.2f}s"
            )

    # ---------------------------------------------------------
    # 3. SWEEP CROSS-CLUSTER RATIO (5%, 15%, 30%, 50%)
    # ---------------------------------------------------------
    print("\n=== 3. CROSS-CLUSTER RATIO SWEEP (FSNNCluster 4x16) ===")
    for tr in (0.05, 0.15, 0.30, 0.50):
        m_ref = FSNNCluster(n_clusters=4, neurons_per_cluster=16, in_dim=2, out_dim=2, k_nn=6, target_cross_ratio=tr)
        gap, _, _ = structural_audit(m_ref)
        s_accs, x_accs = [], []
        for s in (42, 123):
            torch.manual_seed(s)
            np.random.seed(s)
            Xtr, ytr, Xte, yte = make_hard_spiral(seed=s)
            m_s = FSNNCluster(n_clusters=4, neurons_per_cluster=16, in_dim=2, out_dim=2, k_nn=6, target_cross_ratio=tr)
            acc_s, _, _ = train_eval_once(m_s, Xtr, ytr, Xte, yte, epochs=50, streaming=False)
            s_accs.append(acc_s)

            torch.manual_seed(s)
            np.random.seed(s)
            Xtr_x, ytr_x, Xte_x, yte_x = make_streaming_xor(seq_len=12, seed=s)
            m_x = FSNNCluster(n_clusters=4, neurons_per_cluster=16, in_dim=1, out_dim=2, k_nn=6, target_cross_ratio=tr)
            acc_x, _, _ = train_eval_once(m_x, Xtr_x, ytr_x, Xte_x, yte_x, epochs=50, streaming=True)
            x_accs.append(acc_x)

        print(
            f"  Target {tr*100:4.0f}% (Actual {m_ref.cross_edge_ratio*100:4.1f}%) | "
            f"λ2: {gap:.4f} | Hard Spiral: {np.mean(s_accs):6.2f}% | Streaming XOR-12: {np.mean(x_accs):6.2f}%"
        )


if __name__ == "__main__":
    main()
