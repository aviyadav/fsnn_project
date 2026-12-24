"""FSNNCluster (extended): configurable activations/norms (RQ8), gamma modes (RQ9),
learnable geometry + rebuild_graph (RQ5/RQ15), truncated BPTT via chunk_size (RQ13)."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fsnn_geometry import make_geometry, build_graph, graph_stats


class RMSNorm(nn.Module):
    def __init__(self, n, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.w


class FSNNCluster(nn.Module):
    def __init__(self, input_dim, n_classes, n_per_cluster=16, n_clusters=4,
                 k=6, cross_ratio=0.30, z_scale=1.0, n_steps=8,
                 geometry="fibonacci", radius=1.0, seed=0,
                 rot_offset=None, method="knn", directed=False,
                 cross_mode="shortest", activation="tanh", norm="layer",
                 gamma_mode="neuron", learn_geometry=False):
        super().__init__()
        pos, cid = make_geometry(geometry, n_per_cluster, n_clusters, radius, seed, rot_offset)
        A = build_graph(pos, cid, n_clusters, k, cross_ratio, z_scale,
                        method=method, directed=directed, cross_mode=cross_mode, seed=seed)
        N = n_per_cluster * n_clusters
        self.n_clusters, self.n_per_cluster, self.n_steps = n_clusters, n_per_cluster, n_steps
        self.k, self.cross_ratio, self.z_scale = k, cross_ratio, z_scale
        self.method, self.directed, self.cross_mode = method, directed, cross_mode
        self.rot_offset, self.seed = rot_offset, seed

        pos_t = torch.from_numpy(pos.astype(np.float32))
        if learn_geometry:                                   # RQ15
            self.pos = nn.Parameter(pos_t)
        else:
            self.register_buffer("pos", pos_t)
        self.register_buffer("A", torch.from_numpy(A))
        self.register_buffer("cid", torch.from_numpy(cid.astype(np.int64)))
        self.register_buffer("in_idx", torch.from_numpy(np.flatnonzero(cid == 0)))
        self.register_buffer("out_idx", torch.from_numpy(np.flatnonzero(cid == n_clusters - 1)))
        iu, ju = np.triu_indices(N, 1)
        self._n_cross = int((A[iu, ju] > 0)[cid[iu] != cid[ju]].sum())

        self.W = nn.Parameter(torch.randn(N, N) / math.sqrt(max(k, 1)))
        self.b = nn.Parameter(torch.zeros(N))
        self.gamma_mode = gamma_mode                         # RQ9
        if gamma_mode == "global":
            self.gamma_raw = nn.Parameter(torch.tensor(0.2))
        elif gamma_mode == "cluster":
            self.gamma_raw = nn.Parameter(torch.full((n_clusters,), 0.2))
        elif gamma_mode == "neuron":
            self.gamma_raw = nn.Parameter(torch.full((N,), 0.2))
        elif gamma_mode == "adaptive":
            self.g_proj = nn.Linear(N, N)                    # γ_t depends on current state
        else:
            raise ValueError(gamma_mode)
        self.act = {"tanh": torch.tanh, "sigmoid": torch.sigmoid, "gelu": F.gelu}[activation]
        self.norm = {"layer": nn.LayerNorm(N), "rms": RMSNorm(N), "none": nn.Identity()}[norm]
        self.in_proj = nn.Linear(input_dim, n_per_cluster)
        self.readout = nn.Linear(n_per_cluster, n_classes)

    def _static_gamma(self):
        g = torch.sigmoid(self.gamma_raw)
        if self.gamma_mode == "global":
            return g.expand(self.A.shape[0])
        if self.gamma_mode == "cluster":
            return g[self.cid]
        return g

    def forward(self, x, return_states=False, chunk_size=0, **_):
        """chunk_size > 0 → truncated BPTT (state detached at chunk boundaries)."""
        is_seq = x.dim() == 3
        T = x.shape[1] if is_seq else self.n_steps
        B, N = x.shape[0], self.A.shape[0]
        h = x.new_zeros(B, N)
        W_eff = self.W * self.A
        g_static = None if self.gamma_mode == "adaptive" else self._static_gamma()
        states = []
        for t in range(T):
            if chunk_size and t > 0 and t % chunk_size == 0:
                h = h.detach()
            xt = x[:, t] if is_seq else x
            u = h.new_zeros(B, N)
            u[:, self.in_idx] = self.in_proj(xt)
            a = h @ W_eff.t() + self.b + u
            cand = self.act(self.norm(a))
            g = torch.sigmoid(self.g_proj(h)) if g_static is None else g_static
            h = (1.0 - g) * h + g * cand
            if return_states:
                states.append(h)
        logits = self.readout(h[:, self.out_idx])
        if return_states:
            return logits, torch.stack(states, dim=1)
        return logits

    def rebuild_graph(self):
        """Recompute adjacency from current (possibly learned) positions — RQ5/RQ15."""
        pos = self.pos.detach().cpu().numpy()
        cid = self.cid.cpu().numpy()
        A = build_graph(pos, cid, self.n_clusters, self.k, self.cross_ratio, self.z_scale,
                        method=self.method, directed=self.directed,
                        cross_mode=self.cross_mode, seed=self.seed)
        self.A.copy_(torch.from_numpy(A))
        N = len(cid); iu, ju = np.triu_indices(N, 1)
        self._n_cross = int((A[iu, ju] > 0)[cid[iu] != cid[ju]].sum())

    def graph_info(self):
        return graph_stats(self.A.detach().cpu().numpy(), self.cid.detach().cpu().numpy())


class CompactMLP(nn.Module):
    def __init__(self, input_dim, n_classes, seq_len=0, hidden=64):
        super().__init__()
        d = input_dim * (seq_len if seq_len else 1)
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(d, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x, **_):
        return self.net(x)


def make_model(kind, task, n_per_cluster=16, k=6, cross_ratio=0.30,
               z_scale=1.0, n_steps=8, seed=0, **kw):
    torch.manual_seed(seed)
    if kind == "mlp":
        return CompactMLP(task["input_dim"], task["n_classes"], task["seq_len"])
    return FSNNCluster(task["input_dim"], task["n_classes"], n_per_cluster=n_per_cluster,
                       k=k, cross_ratio=cross_ratio, z_scale=z_scale, n_steps=n_steps,
                       geometry=kind, seed=seed, **kw)
