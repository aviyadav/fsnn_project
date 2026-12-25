import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from fsnn_cluster import FSNNCluster
from mlp import CompactMLP
from baselines import RandomGeometricNN, GridLatticeNN


def count_effective_params(model):
    tot = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if hasattr(model, "A_np"):
        active_edges = int(np.sum(model.A_np))
        return tot - (model.N * model.N) + active_edges
    return tot


def evaluate(model, test_loader, device="cpu"):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.view(xb.size(0), -1).to(device)
            yb = yb.to(device)
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    return (correct / max(1, total)) * 100.0


def train_and_eval(model, train_loader, test_loader, epochs=20, lr=2e-3, device="cpu"):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_acc = 0.0
    best_ep = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.view(xb.size(0), -1).to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        avg_loss = running_loss / len(train_loader.dataset)
        acc = evaluate(model, test_loader, device)
        if acc > best_acc:
            best_acc = acc
            best_ep = ep

        if ep in (1, 5, 10, 15, epochs):
            print(f"    Epoch {ep:2d}/{epochs} | Train Loss: {avg_loss:.4f} | Test Acc: {acc:6.2f}% (Best: {best_acc:6.2f}% @ep{best_ep})")

    elapsed = time.perf_counter() - t0
    return best_acc, best_ep, elapsed


def main():
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"=== MNIST BENCHMARK (784 -> 32 | N=128 | 20 Epochs | Device: {device}) ===")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_full = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_full = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    N_TRAIN = 6000
    N_TEST = 2000
    train_ds = Subset(train_full, range(N_TRAIN))
    test_ds = Subset(test_full, range(N_TEST))

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    print(f"Dataset: MNIST ({N_TRAIN} train / {N_TEST} test)\n")

    models = {
        "FSNNCluster (4x32, 15%)": FSNNCluster(
            n_clusters=4, neurons_per_cluster=32, in_dim=784, out_dim=10,
            T=6, k_nn=6, target_cross_ratio=0.15, use_kernel=False, gamma_mode="learnable",
        ),
        "Random Geo (N=128)": RandomGeometricNN(
            N=128, in_dim=784, out_dim=10, io_size=32, T=6, k_nn=6, seed=seed,
        ),
        "Grid Lattice (N=128)": GridLatticeNN(
            N=128, in_dim=784, out_dim=10, io_size=32, T=6, k_nn=6,
        ),
        "CompactMLP (hidden=32)": CompactMLP(
            in_dim=784, hidden_dim=32, out_dim=10, num_hidden_layers=2,
        ),
    }

    EPOCHS = 20
    results = []

    for name, model in models.items():
        eff_p = count_effective_params(model)
        extra = ""
        if hasattr(model, "cross_edge_ratio"):
            extra = f" | Cross: {model.cross_edge_ratio*100:.1f}% | z_scale: {model.used_z_scale:.3f}"
        print(f"--> Training {name} | Eff Params: {eff_p:,}{extra}")
        best_acc, best_ep, dt = train_and_eval(model, train_loader, test_loader, epochs=EPOCHS, lr=2e-3, device=device)
        results.append((name, eff_p, best_acc, best_ep, dt))
        print(f"    Done in {dt:.2f}s | Best Test Acc: {best_acc:.2f}% (epoch {best_ep})\n")

    print("=== SUMMARY (MNIST — 784 -> 32, 20 EPOCHS) ===")
    print(f"{'Model':25s} | {'Eff Params':>10s} | {'Best Acc':>9s} | {'Best Ep':>7s} | {'Time':>7s}")
    print("-" * 72)
    for name, eff_p, best_acc, best_ep, dt in results:
        print(f"{name:25s} | {eff_p:10,d} | {best_acc:8.2f}% | {best_ep:7d} | {dt:6.2f}s")


if __name__ == "__main__":
    main()
