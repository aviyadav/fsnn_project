"""Synthetic task generators + an offline MNIST-like task (sklearn digits)."""
import numpy as np
import torch


def _split(X, y, n_train, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    tr, te = idx[:n_train], idx[n_train:]
    return (torch.as_tensor(X[tr], dtype=torch.float32),
            torch.as_tensor(y[tr], dtype=torch.long),
            torch.as_tensor(X[te], dtype=torch.float32),
            torch.as_tensor(y[te], dtype=torch.long))


def make_spirals(n=3200, noise=0.30, turns=3.0, seed=0):
    """Two interleaved noisy spirals ('Hard Spiral')."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    t = rng.uniform(0.05, 1.0, n)
    r = 4.0 * t
    theta = turns * np.pi * t + y * np.pi
    X = np.stack([r * np.cos(theta), r * np.sin(theta)], 1)
    X += rng.normal(0, noise, X.shape)
    return (X / 4.0).astype(np.float32), y.astype(np.int64)


def make_rings(n=3200, noise=0.10, factor=0.45, seed=0):
    """Inner vs outer noisy ring ('Rings')."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    r = np.where(y == 0, factor, 1.0) + rng.normal(0, noise, n)
    t = rng.uniform(0, 2 * np.pi, n)
    X = np.stack([r * np.cos(t), r * np.sin(t)], 1)
    return X.astype(np.float32), y.astype(np.int64)


def make_streaming_xor(n=3200, length=12, seed=0):
    """One bit per time step (encoded as -1/+1); label = XOR (parity) of all bits.

    The article does not fully specify XOR-12; parity-of-a-bit-stream is the
    natural streaming interpretation and stresses temporal memory.
    """
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(n, length))
    y = bits.sum(1) % 2
    X = (bits.astype(np.float32) * 2.0 - 1.0)[..., None]     # (n, T, 1)
    return X, y.astype(np.int64)


def get_task(name, n_train=2400, n_test=800, seed=0):
    """Return dict of tensors + metadata. seq_len = 0 means static input."""
    if name == "spiral":
        X, y = make_spirals(n_train + n_test, seed=seed); seq_len = 0
    elif name == "rings":
        X, y = make_rings(n_train + n_test, seed=seed); seq_len = 0
    elif name in ("xor12", "xor20"):
        length = 12 if name == "xor12" else 20
        X, y = make_streaming_xor(n_train + n_test, length, seed)
        seq_len = length
    elif name == "digits":                                    # offline MNIST stand-in
        from sklearn.datasets import load_digits
        d = load_digits()
        X, y = d.data.astype(np.float32) / 16.0, d.target.astype(np.int64)
        n_train = min(n_train, 1300)
        seq_len = 0
    else:
        raise ValueError(name)
    Xtr, ytr, Xte, yte = _split(X, y, n_train, seed + 1)
    return {"name": name, "Xtr": Xtr, "ytr": ytr, "Xte": Xte, "yte": yte,
            "input_dim": X.shape[-1], "n_classes": int(y.max() + 1), "seq_len": seq_len}
