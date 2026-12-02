# TurboMuon-NS3

**Standalone Pure-JAX/XLA Implementation of Fused Fourth-Root Row-AOL + Schatten-8/Gershgorin-2 + Staged Zolotarev $K=3$ Polar Newton-Schulz Optimizer**

`turbomuon-ns3` is a zero-external-dependency (pure `jax` + `numpy`) Apache-2.0 optimizer engineered for TPU MXUs and modern accelerators. It captures the spectral conditioning benefits of full-matrix orthogonalized updates (Muon / NorMuon) while reducing optimizer state HBM by **2.88× vs. Amortized SOAP** and **~2×–4× vs. FP32 AdamW**, executing all hidden transformer projections in a minimal number of canonical-batched `lax.dot_general` calls.

---

## Method Overview

For each hidden 2D or stacked 3D weight matrix $W \in \mathbb{R}^{B \times r \times c}$ with Nesterov-lookahead gradient $U$:

1. **Scale-Invariant Dynamic Pre-Centering:**
   Normalizes $X_0 = U / \lVert U \rVert_\infty$ (clamped safely at $10^{-30}$ to prevent FP32 subnormal flush-to-zero), then scales to unit per-row Frobenius norm $X \leftarrow X_0 / (\lVert X_0 \rVert_F / \sqrt{m})$ after transposing if $r > c$ so $m = \min(r, c) \le n = \max(r, c)$. This guarantees zero `NaN`/`Inf` down to $10^{-18}$ gradient scales and up to $10^6$ outliers.

2. **Fused Fourth-Root Row-AOL Preconditioning:**
   Computes the Gram matrix $M = X X^\top$ in BF16 MXU with FP32 accumulation and fuses row-equilibration $s_i = (\sum_j M_{ij}^2)^{-1/4}$ directly into Step 1:

   ```math
   X \leftarrow \mathrm{diag}(s)\, X, \qquad A = \mathrm{diag}(s)\, M\, \mathrm{diag}(s)
   ```

3. **Zero-Extra-Matmul Schatten-8 / Gershgorin-2 Spectral Bound:**
   Reuses $A^2$ (already needed for the Step 1 quintic polynomial) to compute a tight upper bound on $\lambda_{\max}(A)$:

   ```math
   \lambda_{\text{ub}} = \lVert A \rVert_F \cdot \min\!\left(\lVert A_n^2 \rVert_F^{1/2},\; \Big(\max_i \sum_j |(A_n^2)_{ij}|\Big)^{1/2}\right), \qquad A_n = \frac{A}{\lVert A \rVert_F}
   ```

   Rescaling $X \leftarrow X / \sqrt{\lambda_{\text{ub}}}$, $A \leftarrow A / \lambda_{\text{ub}}$, and $A^2 \leftarrow A_n^2 \cdot (\lVert A \rVert_F / \lambda_{\text{ub}})^2$ ensures $\sigma_{\max}(X) \le 1$ without extra matmuls.

4. **Staged Zolotarev-Remez $K=3$ Quintic Polar Newton-Schulz:**
   Evaluates $X_{k+1} = a_k X_k + (b_k A_k + c_k A_k^2) X_k$ for 3 optimal minimax stages (`TURBO_NS3_COEFFS`), converging in **3 iterations** instead of 5 standard Newton-Schulz steps (cost per matrix: $3(4m^2 n + 2m^3)$ FLOPs).

5. **NorMuon `row_v` + BF16 Momentum + Canonical Shape Batching:**
   - Stores hidden momentum in `bfloat16` (`2 B/param`) and output-neuron variance `row_v` in `float32` (`4 B/output_neuron`).
   - Groups all hidden 2D and stacked 3D `[L, r, c]` matrices by canonical shape $(\min(r, c), \max(r, c))$ — merging `[L, D, d_ff]` (`w_gate`, `w_up`) and `[L, d_ff, D]` (`w_down`) into a single batched `lax.dot_general` call.
   - Retains FP32 **AdamW** on Zipfian token embeddings (`tok_emb`, `embed`, `lm_head`), routers, and 1D/stacked normalization layers (`rms_*`, `q_norm`, `k_norm`, `ln_*`), strictly enforcing `weight_decay = 0.0` on all embeddings and norms.

---

## Measured TPU v5e-1 Results

All language-modeling benchmarks below were measured on Google Cloud **TPU v5e-1** with synchronized wall-clock timing (`jax.block_until_ready()`), byte-level bits-per-byte (BPB) evaluation, and exact optimizer FLOP/HBM accounting:

| Benchmark | Optimizer | Tokens | Val BPB | Delta vs Baseline | Wall-Clock / State HBM |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Anchor-10M** | FP32 AdamW | 50.33M | `1.4724` | — | — |
| **Anchor-10M** | **TurboMuon-NS3** | 50.33M | **`1.4231`** | **`-0.0493 BPB`** | — |
| **Anchor-10M (20×N)** | Amortized SOAP v2 | 200.15M | `1.2827` | `-0.0034 BPB` (`R_phys = 1.0128×`) | `589.5 s` / `760.1 MB` HBM |
| **Anchor-10M (20×N)** | **TurboMuon-NS3** | 200.15M | `1.2861` | Baseline (`20×N`) | **`576.8 s` (`-2.2%` step time) / `263.6 MB` (`2.88×` less HBM)** |
| **Anchor-25M** (`QK-Norm` + `StaticCap-ACE-Head`) | FP32 AdamW | 125.04M | `1.2705` | Baseline | — |
| **Anchor-25M** (`QK-Norm` + `StaticCap-ACE-Head`) | **TurboMuon-NS3** | 125.04M | **`1.2381`** | **`-0.0324 BPB`** | — |

---

## Quickstart

### Installation

```bash
pip install -e .
```

### Usage

```python
import jax
import jax.numpy as jnp
from turbomuon_ns3 import TurboMuonConfig, init_state, update

cfg = TurboMuonConfig(lr_matrix=6e-3, lr_adam=1.5e-3, weight_decay=0.05)
opt_state = init_state(params, cfg)

@jax.jit
def train_step(params, opt_state, batch, lr_scale):
    loss, grads = jax.value_and_grad(loss_fn)(params, batch)
    new_params, new_opt_state, grad_norm = update(params, grads, opt_state, lr_scale, cfg)
    return new_params, new_opt_state, loss, grad_norm
```

### Run Unit Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

### Run Benchmark

```bash
python benchmarks/bench_turbomuon.py --smoke-cpu
```

On TPU v5e-1 / TPU VMs:

```bash
python benchmarks/bench_turbomuon.py --tpu
```

---

## Honest Limitations & Practical Requirements

- **`QK-Norm` (or `QK-Clip`) is required at `d >= 512`:** Spectral orthogonalization increases the spectral norm velocity of query/key projections relative to unnormalized AdamW. At model widths `d >= 512`, apply per-head `q_norm`/`k_norm` (or `QK-Clip`) to prevent attention logit saturation.
- **Zipfian embeddings and routers must stay on AdamW:** Token embeddings (`tok_emb`/`embed`), `lm_head`, and sparse routers exhibit strongly heavy-tailed Zipfian gradient frequencies where uniform spectral orthogonalization degrades convergence. `classify_param` automatically routes these leaves to FP32 AdamW and sets `weight_decay = 0.0` on all embeddings and normalization weights.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
