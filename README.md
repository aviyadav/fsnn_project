# Fibonacci Spiral instead of Layers for Neural Networks — working example

A complete, runnable recreation of the **FSNNCluster** idea from
“What If Neural Networks Didn’t Need Layers? I Built One Around a Fibonacci
Spiral” (C. A. Hamonangan; reference repo:
[github.com/christopherhamonangan/FSNN](https://github.com/christopherhamonangan/FSNN)).

Instead of stacking layers, neurons are placed on several rotated Fibonacci
(golden-angle) spirals, wired together by a sparse geometric graph, and updated
recurrently. The project includes synthetic task generators, the article’s
baselines, a CLI for single runs / connectivity sweeps / benchmarks, two
Streamlit dashboards, and runnable experiments for 20 open research questions
(RQ1–RQ20).

> **Status:** an exploratory re-implementation, not a faithful reproduction of
> every detail of the article — some choices the article leaves unspecified
> (notably the exact XOR task) are documented as assumptions below. Treat
> results as single-seed, small-scale evidence, not conclusions.

## The idea

A conventional network processes data layer by layer. FSNNCluster instead:

1. Places `N = n_clusters × n_per_cluster` neurons in a 2-D plane, on
   rotated Fibonacci spirals (default: 4 clusters × 16 neurons = 64 neurons).
2. Connects each neuron to its `k` nearest neighbours **within its cluster**,
   plus a controlled fraction of **cross-cluster** edges.
3. Runs the same recurrent update for `T` steps. The input is injected only
   into cluster 0; the readout is taken only from the last cluster. Information
   must therefore *travel* through the graph — there is no direct input→output
   path.
4. Masks the weight matrix with the adjacency matrix, so weights exist only
   where an edge exists: the effective matrix is `W ⊙ A`.

```mermaid
flowchart LR
    X[Input x] -->|in_proj| C0[Cluster 0<br/>input]
    C0 -->|recurrent steps<br/>h ← (1−γ)h + γ·act(norm(h·(W⊙A)ᵀ + b + u))| CN[Clusters 1 … C−2]
    CN -->|cross-cluster edges| CL[Last cluster<br/>readout]
    CL -->|readout| Y[Logits]
```

## Architecture details

### Geometry (`fsnn_geometry.py`)

For cluster `c` and neuron `n` (0-based, `M` neurons per cluster):

- angle: `θ = n · golden_angle + c · rot_offset`, where
  `golden_angle = π(3 − √5) ≈ 137.508°` and `rot_offset` defaults to
  `2π / n_clusters` (90° for 4 clusters);
- radius: `r = R · √((n + 0.5) / M)` — a uniform-density spiral.

Alternative geometries are implemented for RQ1 / baselines: `random`
(uniform in a disc), `grid`, `hex` (hexagonal lattice), and `ring`
(all neurons on a circle). Cluster count and rotation offset are free
parameters (RQ2, RQ3).

### Graph construction

Distances combine planar distance with a cyclic cluster separation:

```
d(i, j) = √( dx² + dy² + (z_scale · d_cyclic(cid_i, cid_j))² )
```

- **Intra-cluster edges:** each neuron links to its `k` nearest same-cluster
  neighbours (default `k = 6`); the graph is then symmetrised (`A ← A ∨ Aᵀ`).
  A `radius` variant (RQ4) instead connects all same-cluster pairs within a
  median `k`-th-neighbour radius, and a `directed` variant skips symmetrisation.
- **Cross-cluster edges:** the number added is
  `round(cross_ratio / (1 − cross_ratio) · n_intra)`, so `cross_ratio` is the
  intended fraction of *all* edges that are cross-cluster. Which pairs are
  chosen depends on `cross_mode`: `shortest` (closest pairs, default),
  `uniform` (random), or `adjacent` (only cyclically neighbouring clusters) —
  RQ6. `z_scale` (default `1.0`) controls how strongly cluster identity
  penalises cross-cluster proximity.
- **Diagnostics:** `graph_stats()` reports neuron/edge counts, cross-edge
  fraction, mean degree, and `λ₂` — the second-smallest eigenvalue of the
  graph Laplacian (algebraic connectivity). The article’s “connectivity
  paradox” is that raising `λ₂` / cross-connectivity does not reliably raise
  accuracy; the sweep below tests this directly.

### Recurrence (`fsnn_model.py`)

At each step `t`, with state `h` (shape `batch × N`):

```
a    = h @ (W ⊙ A)ᵀ + b + u          # u = in_proj(x_t), zero except cluster 0
cand = act(norm(a))                   # default: LayerNorm + tanh
h    = (1 − γ) · h + γ · cand         # leaky state update
```

- `γ` is learnable via `sigmoid(γ_raw)`. Modes (RQ9): `neuron` (one per
  neuron, default), `cluster`, `global`, or `adaptive` (`γ_t` predicted from
  the current state by a linear layer).
- Activation / normalisation are configurable (RQ8): `tanh` / `gelu` /
  `sigmoid` × `layer` / `rms` / `none`.
- Static inputs are repeated for `n_steps` steps (default 8); sequences are
  consumed one time step per update. `forward(..., chunk_size=k)` detaches the
  state every `k` steps, giving truncated BPTT (RQ13).
- `rebuild_graph()` recomputes `A` from current positions — used for dynamic
  connectivity (RQ5) and learnable geometry (RQ15, where positions become a
  trainable parameter, optimised at 0.3× the base learning rate).

## Tasks (`fsnn_data.py`)

All tasks are synthetic and generated locally (no downloads). Default split:
2,400 train / 800 test (`seed = 0`).

| Task | Type | Description |
|---|---|---|
| `spiral` | static, 2-D, binary | Two interleaved noisy spirals (“Hard Spiral”): 3 turns, noise σ = 0.30 |
| `rings` | static, 2-D, binary | Inner (r ≈ 0.45) vs outer (r ≈ 1.0) noisy rings, noise σ = 0.10 |
| `xor12` / `xor20` | streaming, 1-D, binary | One bit (±1) per time step; label = parity (XOR) of all 12 / 20 bits |
| `digits` | static, 8×8, 10 classes | `sklearn` digits — an offline MNIST stand-in (1,300 train / rest test) |

**Assumption to be aware of:** the article does not fully specify XOR-12.
Here it is interpreted as *parity of a bit stream*, which stresses temporal
memory. This is a guess, and it is the hardest task in the suite (see Results).

## Baselines

| Model | What it is |
|---|---|
| `fibonacci` | FSNNCluster on Fibonacci spirals (the proposal) |
| `random` | Same recurrence, neurons uniform in a disc |
| `grid` | Same recurrence, neurons on a square grid |
| `mlp` | Compact MLP: flatten → 64 → ReLU → 64 → ReLU → classes |

⚠️ **Not an equal comparison on sequences:** the MLP sees the whole flattened
sequence at once, while FSNN processes it as a stream. The dashboard flags
this whenever an MLP is run on `xor12` / `xor20`.

## Training protocol

Shared by `train.py` and `experiments_rq.py` (`fit`):

- Optimiser: Adam, `lr = 3e-3` (configurable); loss: cross-entropy;
  batch size 128; gradient clipping at norm 1.0.
- Full BPTT by default; CUDA if available, else CPU.
- Defaults: `m = 16` neurons/cluster, `k = 6`, `cross = 0.30`, `z_scale = 1.0`,
  `steps = 8`, `epochs = 60`, `seed = 0`.
- Results are saved as JSON under `runs/` (CLI) or CSV under `runs/rq/`
  (RQ experiments), and can be re-viewed in the dashboards.

## How to run (PIP)

```bash
pip install -r requirements.txt   # torch, numpy, pandas, plotly, streamlit, scikit-learn torchvision

# Interactive dashboards
streamlit run dashboard.py        # geometry, graph, λ₂, training, dynamics, sweep, saved runs
streamlit run rq_lab.py           # run & visualise RQ1–RQ20

# CLI experiments (results saved to runs/)
python train.py single --task spiral --epochs 40
python train.py single --task xor12 --epochs 100
python train.py sweep  --task xor12 --epochs 60      # cross ratios 5% / 15% / 30% / 50%
python train.py benchmark --epochs 40                # FSNN vs Random vs Grid vs MLP

# Individual research questions
python experiments_rq.py --rq 1 --task spiral --epochs 25
python experiments_rq.py --rq 7 11 --task xor12 --epochs 30
python experiments_rq.py --rq all --epochs 15
```

`train.py` subcommands:

| Command | Purpose | Key options |
|---|---|---|
| `single` | Train one model, print graph stats + per-epoch progress | `--model {fibonacci,random,grid,mlp}`, plus common options |
| `sweep` | Train Fibonacci at several cross ratios, print edges / cross% / λ₂ / accuracy | `--ratios 0.05 0.15 0.30 0.50` |
| `benchmark` | Models × tasks table with accuracy, parameter count, wall time | `--tasks …`, `--models …` |

Common options (all subcommands): `--task {spiral,rings,xor12,xor20,digits}`,
`--m`, `--k`, `--cross`, `--zscale`, `--steps`, `--epochs`, `--lr`, `--seed`.
Run `python train.py --help` / `python experiments_rq.py --help` for details.

`dashboard.py` tabs: **Geometry & graph** (positions, adjacency, λ₂),
**Dataset** (scatter / bit-stream / digit previews), **Train** (live loss &
accuracy, confusion matrix), **Dynamics** (per-step state heatmap, γ per
neuron, `‖h_t − h_{t−1}‖` convergence), **Connectivity sweep** (accuracy vs
λ₂), **Saved runs** (JSON from `train.py`).

`rq_lab.py` picks one RQ, sets task / epochs / neurons-per-cluster / seed,
runs it, and plots the resulting table; it also lists saved `runs/rq/*.csv`.

## File map

| File | Role |
|---|---|
| `fsnn_geometry.py` | Spiral / alternative geometries, distance metric, graph construction, `graph_stats` |
| `fsnn_model.py` | `FSNNCluster` (recurrence, γ modes, activations, learnable geometry), `CompactMLP`, `make_model` |
| `fsnn_data.py` | Task generators (`spiral`, `rings`, streaming XOR, `digits`) and train/test splits |
| `train.py` | Training loop + `single` / `sweep` / `benchmark` CLI |
| `experiments_rq.py` | Runnable implementations of RQ1–RQ20, with a `RQS` registry and CSV output |
| `dashboard.py` | Main Streamlit lab (geometry, training, dynamics, sweep) |
| `rq_lab.py` | Streamlit lab for the 20 research questions |
| `runs/` | Saved outputs: `*.json` from `train.py`, `rq/*.csv` from `experiments_rq.py` |

## Results so far

Saved benchmark (`runs/benchmark_xor12_20261225_041142.json` — 40 epochs,
`seed 0`, `m = 16`, `k = 6`, `cross = 0.30`; single run, no error bars):

| Task | Fibonacci | Random | Grid | MLP |
|---|---:|---:|---:|---:|
| spiral | 95.75% | 94.75% | 94.38% | 93.75% |
| rings | 99.62% | 99.50% | 99.25% | 99.75% |
| xor12 | 49.88% | 49.38% | 48.50% | 95.25% |
| xor20 | 50.88% | 46.50% | 48.50% | 50.12% |

Reading: on the static tasks the Fibonacci geometry is competitive with (but
not clearly better than) random/grid placements and the MLP. On streaming
parity the recurrent models are at chance (~50%) at 40 epochs, while the
flattened MLP solves XOR-12 — consistent with the parity task being a hard
temporal-memory test for this recurrence at these settings, and with the
MLP’s unfair whole-sequence view. A single `spiral` run
(`runs/single_spiral_20261225_040637.json`) reached 95.75% with a 64-neuron,
326-edge graph (98 cross edges, mean degree 10.19, λ₂ = 2.854).

## Open research questions

Each RQ below is implemented in `experiments_rq.py` (and runnable from
`rq_lab.py`). The right-hand column states what the code actually probes —
several are first-pass probes, not definitive studies.

| # | Question | How it is probed here |
|---|---|---|
| RQ1 | Geometric Distribution — How does replacing the Fibonacci spiral with alternative geometric distributions affect accuracy, connectivity, and efficiency? | Fibonacci vs random / grid / hex / ring, reporting accuracy, edges, λ₂, wall time |
| RQ2 | Number of Clusters — How does varying the number of spiral clusters affect information propagation, recurrent dynamics, and task performance? | `C ∈ {1, 2, 4, 8}` with 64 neurons fixed |
| RQ3 | Rotational Configuration — How do different angular offsets between clusters affect topology, cross-cluster connectivity, and learning? | Offsets {0°, 45°, 90°, 135°} |
| RQ4 | Graph Construction — How do k-NN, radius-based, adaptive, and directed construction methods compare? | kNN vs auto-radius vs directed kNN (adaptive construction not yet implemented) |
| RQ5 | Dynamic Connectivity — Can FSNNCluster improve by dynamically modifying graph connections during training? | Static vs rewiring every 5 epochs by top-\|W\| cross edges, or by learned geometry |
| RQ6 | Cross-Cluster Connectivity Distribution — How do different distributions of cross-cluster edges affect exchange and performance, independently of the overall ratio? | `shortest` vs `uniform` vs `adjacent` at a fixed 30% ratio |
| RQ7 | Information Propagation — What paths do input signals follow across neurons and clusters during successive recurrent updates, and how do they change over time? | Impulse response: pulse into cluster 0, measure arrival step at the readout cluster vs cross ratio |
| RQ8 | Recurrent Update Functions — How do alternative activations, normalisations, and state-update equations affect stability and learning? | Activation × normalisation grid (3 × 3) |
| RQ9 | Adaptive State Retention — Can neuron-specific or dynamically adjusted state-retention mechanisms improve preservation and updating of information? | γ modes: global / per-cluster / per-neuron / state-adaptive |
| RQ10 | Cluster Specialization — Do individual clusters develop distinct computational roles, and how can these be identified quantitatively? | Per-cluster activation statistics + linear-probe accuracy on final states |
| RQ11 | Recurrent Stability and Convergence — Under what conditions do recurrent states converge, oscillate, or become unstable? | Spectral radius ρ(W⊙A) before/after training, convergence steps, λ₂ vs cross ratio |
| RQ12 | Temporal Memory Capacity — How much sequential information can FSNNCluster retain, distinguish, and reconstruct as sequence length and temporal dependency increase? | Delayed-recall delays {2…16} and XOR lengths {8…24} |
| RQ13 | Learning Algorithms — How do full BPTT, truncated BPTT, and local learning methods affect convergence, accuracy, and cost? | Full BPTT vs TBPTT chunk 8 / chunk 4 (local learning not yet implemented) |
| RQ14 | Parameter Heterogeneity — How does assigning different trainable parameters by geometric position or graph connectivity affect performance? | Weight-init schemes: uniform / cluster-gradient / degree-scaled |
| RQ15 | Learnable Geometry — Can neuron coordinates, spiral parameters, or cluster positions adapt during training to improve topology and performance? | Fixed vs trainable positions with graph rebuild every 5 epochs |
| RQ16 | Internal Representation Formation — What internal representations emerge, and how are they distributed across neurons and clusters? | PCA of readout-cluster final states, coloured by class |
| RQ17 | Network Scalability — How do increasing neuron counts and graph sizes affect accuracy, memory, complexity, and training time? | 8 / 16 / 32 / 48 neurons per cluster: params, sec/epoch, few-epoch accuracy |
| RQ18 | Cross-Task Generalization — How well does FSNNCluster generalise to unseen tasks, longer sequences, and shifted distributions? | Train on A, test on B (spiral↔rings, xor12→xor20), vs direct training |
| RQ19 | Hybrid Architectures — Can integrating FSNNCluster with CNNs, Transformers, RNNs, or GNNs beat each architecture alone? | **Design sketches only — not trained** (CNN / Transformer / GNN / reservoir protocols) |
| RQ20 | Hardware and Computational Efficiency — Can sparse geometric connectivity be exploited for more efficient execution on CPUs, GPUs, or specialised hardware? | CPU timing: dense masked matmul vs sparse COO matmul at N = 64 / 256 / 1024 |

## Limitations and caveats

- **Single seed, small scale.** Default experiments use `seed 0` and ≤ 64
  neurons; differences of a few percent are not significant. Re-run with
  several seeds before drawing conclusions.
- **XOR interpretation is an assumption** (parity of a bit stream), and the
  recurrent models are at chance on it at 40 epochs — see Results.
- **λ₂ is correlational.** The sweep shows whether λ₂ tracks accuracy; it
  does not establish that connectivity *causes* better computation.
- **The model uses a dense masked matmul** (`W ⊙ A`), not a sparse kernel —
  RQ20 benchmarks the sparse alternative, but training does not use it.
- **Known dashboard bug:** the Dynamics tab reads `model.gamma`, which does
  not exist on `FSNNCluster` (the parameter is `gamma_raw`, passed through a
  sigmoid). That tab will error until it is fixed.
- **RQ19 is unimplemented** (protocol sketches only); RQ4’s “adaptive”
  construction and RQ13’s local learning methods are likewise not yet coded.
