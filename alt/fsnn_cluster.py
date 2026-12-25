import math
import numpy as np
import torch
import torch.nn as nn


def generate_spiral_cluster_layout(
    n_clusters: int = 4,
    neurons_per_cluster: int = 32,
    radius: float = 1.0,
    rot_deg: float = 90.0,
):
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    golden_angle = 2.0 * math.pi * (1.0 - 1.0 / phi)
    rot_step = math.radians(rot_deg)

    xs, ys, rs, thetas, zs, c_ids = [], [], [], [], [], []
    for c in range(n_clusters):
        idx = np.arange(neurons_per_cluster, dtype=np.float32)
        r = radius * np.sqrt((idx + 0.5) / neurons_per_cluster)
        theta = idx * golden_angle + c * rot_step
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        z_angle = 2.0 * math.pi * (c / n_clusters)

        xs.append(x)
        ys.append(y)
        rs.append(r)
        thetas.append(theta)
        zs.append(np.full(neurons_per_cluster, z_angle, dtype=np.float32))
        c_ids.append(np.full(neurons_per_cluster, c, dtype=np.int64))

    return {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "r": np.concatenate(rs),
        "theta": np.concatenate(thetas),
        "z_angle": np.concatenate(zs),
        "cluster_id": np.concatenate(c_ids),
    }


def _build_adj_for_z_scale(
    x: np.ndarray,
    y: np.ndarray,
    z_angle: np.ndarray,
    c_id: np.ndarray,
    k_nn: int,
    z_scale: float,
):
    N = len(x)
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    dz = z_angle[:, None] - z_angle[None, :]
    z_dist = z_scale * np.sqrt(2.0 * (1.0 - np.cos(dz)) + 1e-12)
    dist = np.sqrt(dx**2 + dy**2 + z_dist**2)

    A = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        nbrs = np.argsort(dist[i])
        nbrs = nbrs[nbrs != i][:k_nn]
        A[i, nbrs] = 1.0

    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)

    cross_mask = (c_id[:, None] != c_id[None, :]).astype(np.float32)
    total_edges = max(1.0, float(np.sum(A)))
    cross_ratio = float(np.sum(A * cross_mask) / total_edges)
    return A, dist, cross_ratio


def build_cluster_graph_calibrated(
    layout: dict,
    k_nn: int = 6,
    target_cross_ratio: float = 0.15,
    z_scale: float = None,
):
    x, y, theta, z_angle, c_id = (
        layout["x"],
        layout["y"],
        layout["theta"],
        layout["z_angle"],
        layout["cluster_id"],
    )

    if z_scale is None:
        lo, hi = 0.01, 2.0
        best = None
        best_err = float("inf")
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            A_m, dist_m, cr_m = _build_adj_for_z_scale(x, y, z_angle, c_id, k_nn, mid)
            err = abs(cr_m - target_cross_ratio)
            if err < best_err:
                best_err = err
                best = (A_m, dist_m, cr_m, mid)
            if cr_m > target_cross_ratio:
                lo = mid
            else:
                hi = mid
        A, dist, cross_ratio, used_z = best
    else:
        A, dist, cross_ratio = _build_adj_for_z_scale(x, y, z_angle, c_id, k_nn, z_scale)
        used_z = float(z_scale)

    dtheta = theta[:, None] - theta[None, :]
    return (
        A,
        (dist**2).astype(np.float32),
        np.cos(dtheta).astype(np.float32),
        cross_ratio,
        float(used_z),
    )


class FSNNCluster(nn.Module):
    def __init__(
        self,
        n_clusters: int = 4,
        neurons_per_cluster: int = 32,
        in_dim: int = 784,
        out_dim: int = 10,
        T: int = 6,
        k_nn: int = 6,
        rot_deg: float = 90.0,
        target_cross_ratio: float = 0.15,
        z_scale: float = None,
        use_kernel: bool = False,
        gamma_mode: str = "learnable",
        gamma_init: float = 0.55,
        sigma_d: float = 0.6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_clusters = n_clusters
        self.neurons_per_cluster = neurons_per_cluster
        self.N = n_clusters * neurons_per_cluster
        self.T = T
        self.use_kernel = use_kernel
        self.gamma_mode = gamma_mode

        layout = generate_spiral_cluster_layout(
            n_clusters=n_clusters,
            neurons_per_cluster=neurons_per_cluster,
            radius=1.0,
            rot_deg=rot_deg,
        )
        A, dist_sq, cos_dtheta, cross_ratio, used_z = build_cluster_graph_calibrated(
            layout,
            k_nn=k_nn,
            target_cross_ratio=target_cross_ratio,
            z_scale=z_scale,
        )

        self.layout = layout
        self.A_np = A
        self.num_edges = int(np.sum(A) / 2)
        self.cross_edge_ratio = cross_ratio
        self.used_z_scale = used_z

        self.register_buffer("A", torch.tensor(A, dtype=torch.float32))
        self.register_buffer("dist_sq", torch.tensor(dist_sq, dtype=torch.float32))
        self.register_buffer("cos_dtheta", torch.tensor(cos_dtheta, dtype=torch.float32))
        self.register_buffer("r", torch.tensor(layout["r"], dtype=torch.float32))

        avg_deg = max(1.0, float(np.mean(np.sum(A, axis=1))))
        self.W = nn.Parameter(torch.randn(self.N, self.N) * (1.0 / math.sqrt(avg_deg)))
        self.bias = nn.Parameter(torch.zeros(self.N))

        self.beta_logit = nn.Parameter(torch.tensor(0.0))
        self.log_sigma = nn.Parameter(torch.tensor(math.log(max(sigma_d, 1e-2))))

        if gamma_mode == "learnable":
            init_logit = math.log(gamma_init / (1.0 - gamma_init))
            self.gamma_logit = nn.Parameter(torch.full((self.N,), init_logit))
            self.gamma_fixed = None
        elif gamma_mode == "constant":
            self.register_buffer("gamma_fixed", torch.full((self.N,), gamma_init))
            self.gamma_logit = None
        elif gamma_mode == "radial":
            self.register_buffer("gamma_fixed", 0.25 + 0.65 * self.r)
            self.gamma_logit = None
        else:
            raise ValueError(f"gamma_mode tidak dikenal: {gamma_mode}")

        self.norm = nn.LayerNorm(self.N)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        c_id = layout["cluster_id"]
        in_idx = np.where(c_id == 0)[0]
        out_idx = np.where(c_id == (n_clusters - 1))[0]
        self.register_buffer("input_idx", torch.tensor(in_idx, dtype=torch.long))
        self.register_buffer("readout_idx", torch.tensor(out_idx, dtype=torch.long))

        self.in_proj = nn.Linear(in_dim, len(in_idx))
        self.out_proj = nn.Linear(len(out_idx), out_dim)

    def _get_gamma(self) -> torch.Tensor:
        return torch.sigmoid(self.gamma_logit) if self.gamma_logit is not None else self.gamma_fixed

    def get_effective_weight(self) -> torch.Tensor:
        W_eff = self.W * self.A
        if self.use_kernel:
            beta = torch.sigmoid(self.beta_logit)
            sigma = torch.exp(self.log_sigma).clamp(min=0.05, max=5.0)
            K_geom = torch.exp(-self.dist_sq / (2.0 * (sigma**2))) * self.cos_dtheta
            K_eff = (1.0 - beta) + beta * K_geom
            W_eff = W_eff * K_eff
        return W_eff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        h = torch.zeros(B, self.N, device=x.device)
        u = torch.zeros(B, self.N, device=x.device)
        u[:, self.input_idx] = self.in_proj(x)

        W_eff = self.get_effective_weight()
        gamma = self._get_gamma()

        for _ in range(self.T):
            msg = torch.matmul(h, W_eff.T) + self.bias + u
            h_new = torch.tanh(self.norm(msg))
            h_new = self.drop(h_new)
            h = (1.0 - gamma) * h + gamma * h_new

        return self.out_proj(h[:, self.readout_idx])

    def forward_sequence(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, seq_len, _ = x_seq.shape
        h = torch.zeros(B, self.N, device=x_seq.device)
        W_eff = self.get_effective_weight()
        gamma = self._get_gamma()

        for t in range(seq_len):
            u = torch.zeros(B, self.N, device=x_seq.device)
            u[:, self.input_idx] = self.in_proj(x_seq[:, t, :])
            msg = torch.matmul(h, W_eff.T) + self.bias + u
            h_new = torch.tanh(self.norm(msg))
            h_new = self.drop(h_new)
            h = (1.0 - gamma) * h + gamma * h_new

        return self.out_proj(h[:, self.readout_idx])
