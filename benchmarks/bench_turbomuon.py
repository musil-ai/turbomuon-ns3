"""
Reproducible Standalone Benchmark for TurboMuon-NS3
===================================================

Reports:
  1. Polar-NS3 SVD orthogonality residual (||U U^T - I||_F / sqrt(m)) vs NS5 and
     numerical stability across 1e-18 .. 1e6+ extreme gradient scales.
  2. Synchronized `jax.jit` optimizer step latency (`jax.block_until_ready(...)`).
  3. Exact Polar-NS3 matmul FLOPs/step vs standard NS5 and Amortized SOAP (K=25).
  4. Optimizer state HBM footprint vs FP32 AdamW and Amortized SOAP.

Usage:
  python benchmarks/bench_turbomuon.py --smoke-cpu
  python benchmarks/bench_turbomuon.py --tpu
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Any, Dict, Tuple

# Allow running directly from repository root without prior `pip install -e .`
_REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _REPO_SRC not in sys.path and os.path.isdir(_REPO_SRC):
    sys.path.insert(0, _REPO_SRC)

import jax
import jax.numpy as jnp

from turbomuon_ns3 import (
    TurboMuonConfig,
    classify_param,
    estimate_state_bytes,
    exact_polar_ns_flops,
    init_state,
    polar_ns3,
    update,
)


def _ortho_err(u: jax.Array) -> float:
    r, c = u.shape[-2], u.shape[-1]
    m = min(r, c)
    gram = (
        jnp.matmul(u, jnp.swapaxes(u, -2, -1))
        if r <= c
        else jnp.matmul(jnp.swapaxes(u, -2, -1), u)
    )
    return float(jnp.linalg.norm(gram - jnp.eye(m, dtype=jnp.float32)) / math.sqrt(float(m)))


def _ns5_reference(g: jax.Array, steps: int = 5) -> jax.Array:
    x = g.astype(jnp.float32)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = jnp.swapaxes(x, -2, -1)
    x = x / jnp.maximum(jnp.linalg.norm(x), 1e-7)
    a, b, c = 3.44450, -4.77500, 2.03150
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = jnp.swapaxes(x, -2, -1)
    return x


def _conditioned_square(key: jax.Array, n: int, kappa: float) -> jax.Array:
    k1, k2 = jax.random.split(key)
    q1, _ = jnp.linalg.qr(jax.random.normal(k1, (n, n)))
    q2, _ = jnp.linalg.qr(jax.random.normal(k2, (n, n)))
    s = jnp.geomspace(1.0, 1.0 / kappa, n)
    return (q1 * s[None, :]) @ q2.T


def _build_synthetic_transformer(
    vocab: int, d_model: int, d_ff: int, n_layers: int, n_heads: int = 8
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    key = jax.random.PRNGKey(0)
    keys = jax.random.split(key, 10)
    hd = max(1, d_model // n_heads)
    params = {
        "tok_emb": jax.random.normal(keys[0], (vocab, d_model), dtype=jnp.float32) * 0.02,
        "layers": {
            "rms_attn": jnp.ones((n_layers, d_model), dtype=jnp.float32),
            "rms_mlp": jnp.ones((n_layers, d_model), dtype=jnp.float32),
            "q_norm": jnp.ones((n_layers, hd), dtype=jnp.float32),
            "k_norm": jnp.ones((n_layers, hd), dtype=jnp.float32),
            "wq": jax.random.normal(keys[1], (n_layers, d_model, d_model), dtype=jnp.float32) * 0.02,
            "wk": jax.random.normal(keys[2], (n_layers, d_model, d_model), dtype=jnp.float32) * 0.02,
            "wv": jax.random.normal(keys[3], (n_layers, d_model, d_model), dtype=jnp.float32) * 0.02,
            "wo": jax.random.normal(keys[4], (n_layers, d_model, d_model), dtype=jnp.float32) * 0.02,
            "w_gate": jax.random.normal(keys[5], (n_layers, d_model, d_ff), dtype=jnp.float32) * 0.02,
            "w_up": jax.random.normal(keys[6], (n_layers, d_model, d_ff), dtype=jnp.float32) * 0.02,
            "w_down": jax.random.normal(keys[7], (n_layers, d_ff, d_model), dtype=jnp.float32) * 0.02,
        },
        "rms_final": jnp.ones((d_model,), dtype=jnp.float32),
    }
    grads = jax.tree_util.tree_map(lambda p: jax.random.normal(keys[8], p.shape, dtype=p.dtype) * 1e-2, params)
    return params, grads


def _estimate_adamw_and_soap_metrics(
    params: Dict[str, Any], soap_refresh_every: int = 25
) -> Tuple[int, int, float, float]:
    """Return (adamw_bytes, soap_bytes, ns5_flops, soap_flops)."""
    adamw_bytes = 4  # int32 step
    soap_bytes = 4
    ns5_flops = 0.0
    soap_flops = 0.0

    paths_params, _ = jax.tree_util.tree_flatten_with_path(params)
    for path, p in paths_params:
        pstr = ".".join(str(getattr(k, "key", k)) for k in path)
        role = classify_param(pstr, p)
        numel = int(p.size)
        adamw_bytes += 8 * numel

        if role == "matrix":
            b = 1 if p.ndim == 2 else int(p.shape[0])
            m, n = int(p.shape[-2]), int(p.shape[-1])
            # Amortized SOAP FP32 buffers: m, v_rot [b, m, n] + L_cov, Q_L [b, m, m] + R_cov, Q_R [b, n, n]
            soap_bytes += 4 * (2 * b * m * n + 2 * b * m * m + 2 * b * n * n)

            sm, sn = float(min(m, n)), float(max(m, n))
            ns5_flops += float(b) * 5.0 * (4.0 * sm * sm * sn + 2.0 * sm * sm * sm)
            step_mm = 8.0 * float(b) * (float(m * m * n) + float(m * n * n))
            qr_amort = (3.333 * float(b) * (float(m**3) + float(n**3))) / float(soap_refresh_every)
            soap_flops += step_mm + qr_amort
        else:
            soap_bytes += 8 * numel

    return adamw_bytes, soap_bytes, ns5_flops, soap_flops


def main() -> None:
    parser = argparse.ArgumentParser(description="TurboMuon-NS3 standalone benchmark")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke-cpu", action="store_true", help="Run compact CPU benchmark (default)")
    mode.add_argument("--tpu", action="store_true", help="Run Anchor-10M scale TPU benchmark")
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--vocab", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()

    is_tpu_mode = bool(args.tpu)
    d_model = args.d_model if args.d_model is not None else (512 if is_tpu_mode else 256)
    d_ff = args.d_ff if args.d_ff is not None else (1536 if is_tpu_mode else 768)
    n_layers = args.n_layers if args.n_layers is not None else (8 if is_tpu_mode else 4)
    vocab = args.vocab if args.vocab is not None else (16384 if is_tpu_mode else 4096)

    print(f"Backend: {jax.default_backend()} | Devices: {len(jax.devices())} | JAX: {jax.__version__}")
    print(f"Model config: L={n_layers}, D={d_model}, d_ff={d_ff}, V={vocab}")
    print("-" * 72)

    # 1. Orthogonality & extreme-scale check
    key = jax.random.PRNGKey(42)
    cases = [
        ("Square 128x128 (kappa=10)", _conditioned_square(key, 128, 10.0)),
        ("Square 128x128 (kappa=20)", _conditioned_square(jax.random.PRNGKey(43), 128, 20.0)),
        ("Rect Wide 64x192 (Gauss)", jax.random.normal(jax.random.PRNGKey(44), (64, 192))),
        ("Rect Tall 192x64 (Gauss)", jax.random.normal(jax.random.PRNGKey(45), (192, 64))),
        ("Rect Wide 1e-18 scale", jax.random.normal(jax.random.PRNGKey(44), (64, 192)) * 1e-18),
    ]
    print("1) Polar-NS3 SVD Orthogonality (||U U^T - I||_F / sqrt(m)) vs NS5:")
    for label, mat in cases:
        u_turbo = polar_ns3(mat, steps=3, use_bf16=True)
        u_ns5 = _ns5_reference(mat, steps=5)
        err_t = _ortho_err(u_turbo)
        err_5 = _ortho_err(u_ns5)
        has_nan = bool(jnp.any(jnp.isnan(u_turbo)))
        print(f"   {label:28s} | NS3={err_t:.5f} | NS5={err_5:.5f} | NaN={has_nan}")

    g_out = jax.random.normal(jax.random.PRNGKey(46), (64, 192)).at[0, 0].set(1e6)
    u_out = polar_ns3(g_out, steps=3, use_bf16=True)
    print(f"   {'Rect Wide 1e6 outlier':28s} | max|U|={float(jnp.max(jnp.abs(u_out))):.5f} | NaN={bool(jnp.any(jnp.isnan(u_out)))}")
    print("-" * 72)

    # 2. FLOPs & State HBM Accounting
    params, grads = _build_synthetic_transformer(vocab=vocab, d_model=d_model, d_ff=d_ff, n_layers=n_layers)
    total_params = sum(int(p.size) for p in jax.tree_util.tree_leaves(params))
    cfg = TurboMuonConfig(use_bf16_mxu=True)

    turbo_bytes = estimate_state_bytes(params, cfg)
    adamw_bytes, soap_bytes, ns5_flops, soap_flops = _estimate_adamw_and_soap_metrics(params)
    turbo_flops = exact_polar_ns_flops(params, cfg)

    mib = 1024.0 * 1024.0
    print("2) Exact Optimizer FLOPs & State HBM Footprint:")
    print(f"   Total parameters     : {total_params / 1e6:7.2f} M")
    print(f"   TurboMuon-NS3 HBM    : {turbo_bytes / mib:7.2f} MiB ({100.0 * turbo_bytes / adamw_bytes:5.1f}% of AdamW, {soap_bytes / turbo_bytes:.2f}x smaller than SOAP)")
    print(f"   FP32 AdamW HBM       : {adamw_bytes / mib:7.2f} MiB")
    print(f"   Amortized SOAP HBM   : {soap_bytes / mib:7.2f} MiB")
    print(f"   Polar-NS3 FLOPs/step : {turbo_flops / 1e6:7.2f} MFLOPs (vs NS5 {ns5_flops / 1e6:.2f} MFLOPs, SOAP {soap_flops / 1e6:.2f} MFLOPs)")
    print("-" * 72)

    # 3. Synchronized JIT Step Latency
    state = init_state(params, cfg)

    @jax.jit
    def jit_step(p, g, st):
        return update(p, g, st, 1.0, cfg)

    # Compile + warmup
    for _ in range(args.warmup):
        params, state, gnorm = jit_step(params, grads, state)
    jax.block_until_ready((params, state, gnorm))

    t0 = time.perf_counter()
    for _ in range(args.steps):
        params, state, gnorm = jit_step(params, grads, state)
        jax.block_until_ready((params, state, gnorm))
    elapsed = time.perf_counter() - t0
    ms_per_step = (elapsed / float(args.steps)) * 1000.0

    print(f"3) Synchronized Optimizer Step Latency (warmup={args.warmup}, steps={args.steps}):")
    print(f"   Synced step latency  : {ms_per_step:7.3f} ms/step | last grad_norm={float(gnorm):.4f}")


if __name__ == "__main__":
    main()
