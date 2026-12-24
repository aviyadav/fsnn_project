"""Geometry + graph construction (extended for RQ experiments).

New vs original version:
  * n_clusters and rotation offset are free parameters        (RQ2, RQ3)
  * 'hex' and 'ring' geometry families                        (RQ1)
  * graph methods: knn / radius / directed                    (RQ4)
  * cross-edge distributions: shortest / uniform / adjacent   (RQ6)
"""
import math
import numpy as np

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


def make_geometry(kind, n_per_cluster, n_clusters=4, radius=1.0, seed=0, rot_offset=None):
    N = n_per_cluster * n_clusters
    cid = np.repeat(np.arange(n_clusters), n_per_cluster)
    rot = rot_offset if rot_offset is not None else 2.0 * math.pi / n_clusters

    if kind == "fibonacci":
        pos = np.zeros((N, 2))
        for c in range(n_clusters):
            for n in range(n_per_cluster):
                theta = n * GOLDEN_ANGLE + c * rot
                r = radius * math.sqrt((n + 0.5) / n_per_cluster)
                pos[c * n_per_cluster + n] = (r * math.cos(theta), r * math.sin(theta))
    elif kind == "random":
        rng = np.random.default_rng(seed)
        r = radius * np.sqrt(rng.random(N))
        t = rng.uniform(0, 2 * math.pi, N)
        pos = np.stack([r * np.cos(t), r * np.sin(t)], 1)
    elif kind == "grid":
        side = int(math.ceil(math.sqrt(N)))
        axis = np.linspace(-radius, radius, side)
        pos = np.array([(x, y) for y in axis for x in axis])[:N]
    elif kind == "hex":
        pts, H = [], int(math.ceil(math.sqrt(N))) + 2
        for q in range(-H, H + 1):
            for r in range(-H, H + 1):
                if abs(q + r) <= H:
                    pts.append((q + r / 2.0, math.sqrt(3.0) / 2.0 * r))
        pts = np.array(pts)
        pts = pts[np.argsort(np.linalg.norm(pts, axis=1))][:N]
        pos = pts / (np.linalg.norm(pts, axis=1).max() + 1e-9) * radius
    elif kind == "ring":
        t = np.linspace(0, 2 * math.pi, N, endpoint=False)
        pos = radius * np.stack([np.cos(t), np.sin(t)], 1)
    else:
        raise ValueError(f"unknown geometry: {kind}")
    return pos, cid


def combined_distance(pos, cid, n_clusters=4, z_scale=1.0):
    d = pos[:, None, :] - pos[None, :, :]
    spatial = np.sqrt((d ** 2).sum(-1))
    dc = np.abs(cid[:, None] - cid[None, :])
    cyclic = np.minimum(dc, n_clusters - dc)
    return np.sqrt(spatial ** 2 + (z_scale * cyclic) ** 2)


def build_graph(pos, cid, n_clusters=4, k=6, cross_ratio=0.30, z_scale=1.0,
                method="knn", directed=False, cross_mode="shortest", seed=0):
    """method: 'knn' | 'radius' ; cross_mode: 'shortest' | 'uniform' | 'adjacent'."""
    N = len(pos)
    D = combined_distance(pos, cid, n_clusters, z_scale)
    np.fill_diagonal(D, np.inf)
    same = cid[:, None] == cid[None, :]
    A = np.zeros((N, N), dtype=bool)

    # ---- intra-cluster edges ----
    if method == "knn":
        for i in range(N):
            cand = np.flatnonzero(same[i]); cand = cand[cand != i]
            if len(cand):
                A[i, cand[np.argsort(D[i, cand])[:k]]] = True
    elif method == "radius":
        thr = []
        for i in range(N):
            cand = np.flatnonzero(same[i]); cand = cand[cand != i]
            if len(cand):
                thr.append(np.sort(D[i, cand])[min(k, len(cand)) - 1])
        rad = float(np.median(thr)) if thr else np.inf
        A |= same & (D <= rad)
        np.fill_diagonal(A, False)
    else:
        raise ValueError(method)
    if not directed:
        A |= A.T

    # ---- cross-cluster edges ----
    n_intra = int((A.sum() if directed else A.sum() // 2))
    if cross_ratio > 0 and n_clusters > 1 and n_intra > 0:
        target = int(round(cross_ratio / (1.0 - cross_ratio) * n_intra))
        iu, ju = np.triu_indices(N, k=1)
        ok = cid[iu] != cid[ju]
        if cross_mode == "adjacent":
            cyc = np.abs(cid[iu] - cid[ju]); cyc = np.minimum(cyc, n_clusters - cyc)
            ok &= cyc == 1
        if directed:                     # orient edges along the cluster cycle
            ok &= ((cid[ju] - cid[iu]) % n_clusters) == 1
        iu, ju = iu[ok], ju[ok]
        if len(iu):
            target = min(target, len(iu))
            if cross_mode == "uniform":
                rng = np.random.default_rng(seed)
                sel = rng.choice(len(iu), size=target, replace=False)
            else:
                sel = np.argsort(D[iu, ju])[:target]
            A[iu[sel], ju[sel]] = True
            if not directed:
                A[ju[sel], iu[sel]] = True
    return A.astype(np.float32)


def graph_stats(A, cid):
    A = np.asarray(A)
    N = len(A)
    directed = not np.allclose(A, A.T)
    Au = (A + A.T) > 0                                # symmetrized view for λ₂
    iu, ju = np.triu_indices(N, 1)
    edges_u = Au[iu, ju]
    n_edges = int(A.sum()) if directed else int(edges_u.sum())
    n_cross = int((edges_u & (cid[iu] != cid[ju])).sum())
    L = np.diag(Au.sum(1)) - Au.astype(float)
    eig = np.linalg.eigvalsh(L)
    return {"neurons": N, "edges": n_edges, "cross_edges": n_cross,
            "cross_fraction": n_cross / max(int(edges_u.sum()), 1),
            "mean_degree": float(A.sum(1).mean()), "lambda2": float(eig[1]),
            "directed": directed}
