"""Training / experiment CLI.

Examples:
    python train.py single --task xor12 --epochs 80
    python train.py single --task spiral --model mlp
    python train.py sweep --task xor12 --epochs 60          # 'connectivity paradox'
    python train.py benchmark --epochs 40                   # models x tasks table
Results are saved as JSON under runs/ (the dashboard can display them).
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from fsnn_data import get_task
from fsnn_model import make_model

RUNS = Path(__file__).parent / "runs"


def evaluate(model, X, y, device, batch=512):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(X), batch):
            pred = model(X[i:i + batch].to(device)).argmax(-1).cpu()
            correct += (pred == y[i:i + batch]).sum().item()
    return correct / len(X)


def train_model(model, task, epochs=40, lr=3e-3, batch_size=128,
                device=None, seed=0, progress_cb=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xtr, ytr, Xte, yte = task["Xtr"], task["ytr"], task["Xte"], task["yte"]
    hist = {"loss": [], "train_acc": [], "test_acc": []}
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(Xtr), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        hist["loss"].append(tot / len(Xtr))
        hist["train_acc"].append(evaluate(model, Xtr, ytr, device))
        hist["test_acc"].append(evaluate(model, Xte, yte, device))
        if progress_cb:
            progress_cb(ep, epochs, hist)
    return hist


def save_run(kind, cfg, payload):
    RUNS.mkdir(exist_ok=True)
    path = RUNS / f"{kind}_{cfg.get('task', 'multi')}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps({"kind": kind, "config": cfg, **payload}, indent=2))
    print(f"saved -> {path}")


def cmd_single(a):
    task = get_task(a.task, seed=a.seed)
    model = make_model(a.model, task, a.m, a.k, a.cross, a.zscale, a.steps, a.seed)
    info = model.graph_info() if hasattr(model, "graph_info") else None
    if info:
        print("graph:", {k: round(v, 4) if isinstance(v, float) else v for k, v in info.items()})

    def cb(ep, n, h):
        if ep == 1 or ep % max(1, n // 10) == 0 or ep == n:
            print(f"epoch {ep:4d}/{n}  loss {h['loss'][-1]:.4f}  test acc {100 * h['test_acc'][-1]:6.2f}%")

    hist = train_model(model, task, a.epochs, a.lr, seed=a.seed, progress_cb=cb)
    save_run("single", vars(a), {"graph": info, "history": hist,
                                 "final_test_acc": hist["test_acc"][-1]})


def cmd_sweep(a):
    task = get_task(a.task, seed=a.seed)
    rows = []
    print(f"{'ratio':>6} {'edges':>6} {'cross%':>7} {'lambda2':>9} {'test acc':>9}")
    for r in a.ratios:
        model = make_model("fibonacci", task, a.m, a.k, r, a.zscale, a.steps, a.seed)
        info = model.graph_info()
        hist = train_model(model, task, a.epochs, a.lr, seed=a.seed)
        acc = hist["test_acc"][-1]
        rows.append({"cross_ratio": r, **info, "test_acc": acc})
        print(f"{r:6.2f} {info['edges']:6d} {100 * info['cross_fraction']:6.1f}% "
              f"{info['lambda2']:9.4f} {100 * acc:8.2f}%")
    save_run("sweep", vars(a), {"rows": rows})


def cmd_benchmark(a):
    import pandas as pd
    rows = []
    for tname in a.tasks:
        task = get_task(tname, seed=a.seed)
        for mname in a.models:
            model = make_model(mname, task, a.m, a.k, a.cross, a.zscale, a.steps, a.seed)
            t0 = time.time()
            hist = train_model(model, task, a.epochs, a.lr, seed=a.seed)
            rows.append({"task": tname, "model": mname,
                         "test_acc": round(100 * hist["test_acc"][-1], 2),
                         "params": sum(p.numel() for p in model.parameters()),
                         "seconds": round(time.time() - t0, 1)})
            print(f"{tname:8s} {mname:10s} acc {rows[-1]['test_acc']:6.2f}%  ({rows[-1]['seconds']}s)")
    df = pd.DataFrame(rows)
    print("\nTest accuracy (%):\n",
          df.pivot(index="model", columns="task", values="test_acc").to_string())
    save_run("benchmark", vars(a), {"rows": rows})


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--task", default="xor12",
                        choices=["spiral", "rings", "xor12", "xor20", "digits"])
        sp.add_argument("--m", type=int, default=16, help="neurons per cluster (4 clusters)")
        sp.add_argument("--k", type=int, default=6)
        sp.add_argument("--cross", type=float, default=0.30)
        sp.add_argument("--zscale", type=float, default=1.0)
        sp.add_argument("--steps", type=int, default=8, help="recurrent steps for static tasks")
        sp.add_argument("--epochs", type=int, default=60)
        sp.add_argument("--lr", type=float, default=3e-3)
        sp.add_argument("--seed", type=int, default=0)

    s1 = sub.add_parser("single"); common(s1)
    s1.add_argument("--model", default="fibonacci", choices=["fibonacci", "random", "grid", "mlp"])
    s2 = sub.add_parser("sweep"); common(s2)
    s2.add_argument("--ratios", type=float, nargs="+", default=[0.05, 0.15, 0.30, 0.50])
    s3 = sub.add_parser("benchmark"); common(s3)
    s3.add_argument("--tasks", nargs="+", default=["spiral", "rings", "xor12", "xor20"])
    s3.add_argument("--models", nargs="+", default=["fibonacci", "random", "grid", "mlp"])
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    {"single": cmd_single, "sweep": cmd_sweep, "benchmark": cmd_benchmark}[args.cmd](args)
