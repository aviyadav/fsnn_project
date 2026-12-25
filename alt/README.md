# `alt/` — Clustered Fibonacci-Spiral Neural Network

This folder is an alternative take on the main project's FSNN. Instead of
placing every neuron on one Fibonacci (phyllotaxis) spiral, neurons are
split into several clusters, each laid out on its own spiral, and the
clusters are linked by a controlled number of cross-cluster edges.

Everything here is self-contained: three model files, a synthetic benchmark
(`ben.py`) and an MNIST benchmark (`mnist.py`).

## Files

| File | What it provides |
| --- | --- |
| `fsnn_cluster.py` | `FSNNCluster`, the clustered spiral model, plus its layout and graph builders |
| `baselines.py` | `RandomGeometricNN` and `GridLatticeNN`, same recurrence on simpler layouts |
| `mlp.py` | `CompactMLP`, a plain feed-forward network used as a reference |
| `ben.py` | Synthetic benchmarks: graph audit, four tasks, cross-cluster ratio sweep |
| `mnist.py` | MNIST benchmark comparing all four models |

The scripts import each other by bare module name (`from fsnn_cluster import ...`),
so they have to be run from inside this folder.

## Models

### `FSNNCluster` (`fsnn_cluster.py`)

**Layout** (`generate_spiral_cluster_layout`)

- There are `n_clusters` clusters with `neurons_per_cluster` neurons each, so
  `N = n_clusters * neurons_per_cluster`.
- Each cluster is a sunflower / phyllotaxis pattern: neuron `i` sits at radius
  `r = sqrt((i + 0.5) / neurons_per_cluster)` and angle `i * golden_angle`.
- Consecutive clusters are rotated by `rot_deg` (default 90°).
- Each cluster also gets a fixed position `z_angle = 2*pi * c / n_clusters` on a
  unit circle. Every neuron in a cluster shares that position.

**Graph construction** (`build_cluster_graph_calibrated`)

- The distance between two neurons is `sqrt(dx^2 + dy^2 + z_dist^2)`, where
  `z_dist` is the chord between the two clusters' positions on the unit circle,
  multiplied by `z_scale`. Neurons in the same cluster have `z_dist = 0`.
- Each neuron connects to its `k_nn` nearest neighbours, and the result is
  symmetrised with `max(A, A.T)`.
- `z_scale` decides how far apart clusters are, and therefore how many edges
  cross a cluster boundary. When `z_scale` is not given, a 24-step bisection
  over `[0.01, 2.0]` searches for the value whose cross-cluster edge ratio is
  closest to `target_cross_ratio`. The closest candidate is kept, because the
  ratio moves in steps as k-nearest-neighbour choices change.
- The actual ratio and the `z_scale` used are stored on the model as
  `cross_edge_ratio` and `used_z_scale`.

**Recurrence**

- Cluster 0 receives the input (`in_proj`); the last cluster is the readout
  (`out_proj`). Information therefore has to cross cluster boundaries to reach
  the output.
- The weight matrix `W` is `N x N` but is multiplied by the adjacency matrix
  `A`, so only edges carry a weight.
- Each step computes `msg = h @ W_eff.T + bias + u`, applies
  `tanh(LayerNorm(msg))`, then blends the result into the state with a
  per-neuron rate `gamma`: `h = (1 - gamma) * h + gamma * h_new`.
- `gamma_mode` selects how `gamma` is set: `"learnable"` (one value per
  neuron), `"constant"`, or `"radial"` (`0.25 + 0.65 * r`).
- `forward(x)` injects the input once and runs `T` steps. `forward_sequence(x)`
  runs one step per time step with a new input each time and keeps the state
  in between.
- With `use_kernel=True`, edge weights are additionally multiplied by a
  geometry kernel `exp(-dist^2 / 2sigma^2) * cos(delta_theta)`, mixed with a
  learned `beta`. Both benchmark scripts leave this switched off.

### Baselines (`baselines.py`, `mlp.py`)

`RandomGeometricNN` and `GridLatticeNN` share one base class and use the same
recurrence as `FSNNCluster`, with a learnable `gamma` and a plain 2D
k-nearest-neighbour graph. They differ only in neuron placement:

- `RandomGeometricNN`: neurons drawn uniformly from the unit disc.
- `GridLatticeNN`: neurons on a rectangular grid.

In both, the input goes to the `io_size` neurons with the smallest `x`, and the
readout comes from the `io_size` neurons with the largest `x`.

`CompactMLP` is a stack of `Linear → LayerNorm → Tanh` blocks (with optional
dropout) followed by a linear head.

## Benchmarks

Both scripts report an "effective parameter" count for graph models that
replaces the `N x N` weight matrix with the number of nonzero entries in `A`.

### `ben.py` — synthetic tasks

1. **Graph audit.** Builds `FSNNCluster` with 16, 25 and 36 neurons per
   cluster and prints the calibrated `z_scale`, cross-cluster ratio, edge
   count, spectral gap of the normalised Laplacian, and a spread time (the
   first step at which 90% of neurons have been reached from the centre).
2. **Four tasks**, each run with seeds 42, 123 and 999, reported as mean and
   standard deviation of accuracy, plus loss and training time:

   | Task | Data | Epochs |
   | --- | --- | --- |
   | A. Hard 2D spiral | Two-class spiral, noise 0.45, 180 train / 420 test | 60 |
   | B. Concentric rings | Three classes at radii 0.4, 1.0, 1.6, 240 train / 360 test | 60 |
   | C. Streaming XOR | 12 bits per sample; label is XOR of first and last bit | 50 |
   | D. Long streaming XOR | Same with 20 bits | 60 |

   The models compared are `FSNNCluster` (4 clusters of 16), the two graph
   baselines (`N=64`, `io_size=16`) and `CompactMLP` (hidden 48, two layers).
   On the streaming tasks the graph models step once per bit; the MLP receives
   the whole sequence flattened.
3. **Cross-cluster ratio sweep.** Repeats the spiral and 12-bit XOR tasks for
   `target_cross_ratio` of 5%, 15%, 30% and 50%, with two seeds and 50 epochs.

Training uses AdamW (`lr=2e-3`, `weight_decay=1e-4`), batch size 32 and
gradient clipping at 1.0.

### `mnist.py` — MNIST

Trains `FSNNCluster` (4 clusters of 32, `T=6`), both graph baselines
(`N=128`, `io_size=32`) and `CompactMLP` (hidden 32, two layers) on the first
6000 training and 2000 test images for 20 epochs (batch size 64), and prints
the best test accuracy for each. The dataset is downloaded to a `data/`
folder in the current directory.

## Running

```sh
cd alt
python ben.py    # synthetic benchmarks
python mnist.py  # MNIST benchmark (downloads MNIST on first run)
```

With the project's virtual environment:

```sh
/home/avinash/codebase/python-base/fsnn_project/.venv/bin/python ben.py
/home/avinash/codebase/python-base/fsnn_project/.venv/bin/python mnist.py
```

Both scripts select CUDA automatically when it is available. Only `torch`,
`numpy` and `torchvision` are required (all listed in the project's
`requirements.txt`).

## Things to know

- `forward_sequence` does not apply dropout, even when `dropout > 0`; `forward`
  does.
- `beta_logit` and `log_sigma` are created even when `use_kernel=False`, so
  they are counted as parameters but have no effect.
- Running `mnist.py` from `alt/` creates `alt/data/`, separate from the
  project's existing `data/` folder.
