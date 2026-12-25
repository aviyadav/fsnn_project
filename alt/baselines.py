import math
import numpy as np
import torch
import torch.nn as nn


def _build_knn_adj(x: np.ndarray, y: np.ndarray, k_nn: int = 6):
    N = len(x)
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    dist = np.sqrt(dx**2 + dy**2)

    A = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        nbrs = np.argsort(dist[i])
        nbrs = nbrs[nbrs != i][:k_nn]
        A[i, nbrs] = 1.0

    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return A


class _BaseGeometricGraphNN(nn.Module):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        in_dim: int = 784,
        out_dim: int = 10,
        io_size: int = 32,
        T: int = 6,
        k_nn: int = 6,
        gamma_init: float = 0.55,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.N = len(x)
        self.T = T
        A = _build_knn_adj(x, y, k_nn=k_nn)

        self.layout = {"x": x, "y": y, "r": np.sqrt(x**2 + y**2)}
        self.A_np = A
        self.num_edges = int(np.sum(A) / 2)

        self.register_buffer("A", torch.tensor(A, dtype=torch.float32))

        avg_deg = max(1.0, float(np.mean(np.sum(A, axis=1))))
        self.W = nn.Parameter(torch.randn(self.N, self.N) * (1.0 / math.sqrt(avg_deg)))
        self.bias = nn.Parameter(torch.zeros(self.N))

        init_logit = math.log(gamma_init / (1.0 - gamma_init))
        self.gamma_logit = nn.Parameter(torch.full((self.N,), init_logit))

        self.norm = nn.LayerNorm(self.N)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Bagi input & readout secara adil (io_size neuron di ujung berbeda)
        order = np.argsort(x)
        in_idx = order[:io_size]
        out_idx = order[-io_size:]
        self.register_buffer("input_idx", torch.tensor(in_idx, dtype=torch.long))
        self.register_buffer("readout_idx", torch.tensor(out_idx, dtype=torch.long))

        self.in_proj = nn.Linear(in_dim, io_size)
        self.out_proj = nn.Linear(io_size, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        h = torch.zeros(B, self.N, device=x.device)
        u = torch.zeros(B, self.N, device=x.device)
        u[:, self.input_idx] = self.in_proj(x)

        W_eff = self.W * self.A
        gamma = torch.sigmoid(self.gamma_logit)

        for _ in range(self.T):
            msg = torch.matmul(h, W_eff.T) + self.bias + u
            h_new = torch.tanh(self.norm(msg))
            h_new = self.drop(h_new)
            h = (1.0 - gamma) * h + gamma * h_new

        return self.out_proj(h[:, self.readout_idx])


class RandomGeometricNN(_BaseGeometricGraphNN):
    def __init__(
        self,
        N: int = 128,
        in_dim: int = 784,
        out_dim: int = 10,
        io_size: int = 32,
        T: int = 6,
        k_nn: int = 6,
        seed: int = 42,
        dropout: float = 0.0,
    ):
        rng = np.random.default_rng(seed)
        r = np.sqrt(rng.uniform(0.0, 1.0, N)).astype(np.float32)
        theta = rng.uniform(0.0, 2.0 * math.pi, N).astype(np.float32)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        super().__init__(
            x=x, y=y, in_dim=in_dim, out_dim=out_dim,
            io_size=io_size, T=T, k_nn=k_nn, dropout=dropout,
        )


class GridLatticeNN(_BaseGeometricGraphNN):
    def __init__(
        self,
        N: int = 128,
        in_dim: int = 784,
        out_dim: int = 10,
        io_size: int = 32,
        T: int = 6,
        k_nn: int = 6,
        dropout: float = 0.0,
    ):
        # Grid 16x8 = 128 (atau persegi panjang terdekat)
        cols = int(math.ceil(math.sqrt(N * 2)))
        rows = int(math.ceil(N / cols))
        xs = np.linspace(-1.0, 1.0, cols, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, rows, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        x = gx.flatten()[:N]
        y = gy.flatten()[:N]
        super().__init__(
            x=x, y=y, in_dim=in_dim, out_dim=out_dim,
            io_size=io_size, T=T, k_nn=k_nn, dropout=dropout,
        )
