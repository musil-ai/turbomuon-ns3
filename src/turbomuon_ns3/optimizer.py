"""
TurboMuon-NS3 in Pure JAX/XLA
=============================

Standalone implementation of TurboMuon-NS3:
  1. Dynamic-range scalar pre-centering (immune to FP32/BF16 underflow & overflow
     across 1e-18 .. 1e6+ gradient scales and exact-zero tensors).
  2. Fused Fourth-Root Row-AOL + Tight Schatten-8 / Gershgorin-2 spectral upper bound
     reusing A^2 with zero extra matrix multiplications.
  3. Staged Zolotarev-Remez K=3 quintic Polar Newton-Schulz in BF16 MXU with FP32
     accumulators.
  4. Canonical (min(r, c), max(r, c)) shape batching so 2D and stacked 3D [L, r, c]
     hidden weight matrices of matching canonical shape execute in a single batched
     `lax.dot_general`.
  5. NorMuon `row_v` output-neuron variance normalization + BF16 momentum on hidden
     matrices, paired with FP32 AdamW on Zipfian `tok_emb`/`embed`/`lm_head`, routers,
     and 1D/stacked norms (`wd = 0.0` on all embeddings and norms).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
from jax import lax

TURBO_NS2_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (4.72622, -10.52717, 7.10095),
    (2.28788, -1.92914, 0.62325),
)

TURBO_NS3_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (5.41687, -13.16372, 9.16685),
    (3.65530, -4.29397, 1.46953),
    (2.15525, -1.61271, 0.46237),
)

_NS5_STEP: Tuple[float, float, float] = (3.44450, -4.77500, 2.03150)


def _get_ns_coeffs(steps: int) -> Tuple[Tuple[float, float, float], ...]:
    """Return staged Zolotarev-Remez quintic polynomial schedule for `steps` iterations."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if steps == 1:
        return (_NS5_STEP,)
    if steps == 2:
        return TURBO_NS2_COEFFS
    if steps == 3:
        return TURBO_NS3_COEFFS
    return TURBO_NS3_COEFFS + (_NS5_STEP,) * (steps - 3)


@dataclass(frozen=True)
class TurboMuonConfig:
    """Configuration for the TurboMuon-NS3 + Hybrid AdamW optimizer."""

    lr_matrix: float = 6e-3
    lr_adam: float = 1.5e-3
    weight_decay: float = 0.05
    beta1: float = 0.95
    beta2_row: float = 0.95
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    grad_clip: float = 1.0
    ns_steps: int = 3
    rms_scale_factor: float = 0.2
    use_bf16_mxu: bool = True
    use_cwd: bool = False
    weight_layout: str = "in_out"


def _leaf_path_str(path: Tuple[Any, ...]) -> str:
    """Convert a JAX PyTree key path tuple into a normalized dotted string."""
    parts: List[str] = []
    for k in path:
        if hasattr(k, "key"):
            parts.append(str(k.key))
        elif hasattr(k, "name"):
            parts.append(str(k.name))
        elif hasattr(k, "idx"):
            parts.append(str(k.idx))
        else:
            parts.append(str(k))
    return ".".join(parts)


def _bmm(a: jax.Array, b: jax.Array, use_bf16: bool) -> jax.Array:
    """Batched matmul `[B, M, K] @ [B, K, N] -> [B, M, N]` FP32 (BF16 MXU on TPU)."""
    op_dtype = jnp.bfloat16 if use_bf16 else jnp.float32
    return lax.dot_general(
        a.astype(op_dtype),
        b.astype(op_dtype),
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )


def polar_ns3(
    g: jax.Array,
    steps: int = 3,
    use_bf16: bool = True,
) -> jax.Array:
    """
    Fused Fourth-Root Row-AOL + Schatten-8/Gershgorin-2 + Staged Zolotarev K=3 Polar-NS.

    Accepts 2D `[r, c]` or batched 3D `[B, r, c]` tensors and returns the approximate
    orthogonal polar factor in FP32 with identical shape. Safe across extreme gradient
    scales (`1e-18` up to `1e6+` outliers) and exact-zero inputs with zero NaNs.
    """
    if g.ndim not in (2, 3):
        raise ValueError(f"polar_ns3 expects a 2D or 3D array, got shape {g.shape}")

    was_2d = g.ndim == 2
    x = g[None, :, :].astype(jnp.float32) if was_2d else g.astype(jnp.float32)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = jnp.swapaxes(x, -2, -1)

    m = x.shape[-2]

    # 1) Dynamic-range pre-scaling: >= 1e-30 prevents FP32 subnormal flush-to-zero (FTZ)
    #    while eliminating squaring underflow at 1e-18 and overflow at 1e6+ outliers.
    abs_max = jnp.max(jnp.abs(x), axis=(-2, -1), keepdims=True)
    x = x / jnp.maximum(abs_max, 1e-30)

    frob = jnp.sqrt(jnp.maximum(jnp.sum(x * x, axis=(-2, -1), keepdims=True), 0.0) + 1e-30)
    scale0 = jnp.maximum(frob / math.sqrt(float(m)), 1e-30)
    x = x / scale0

    # 2) Fused Step 1: M = X X^T + Fourth-Root Row-AOL s_i = (sum_j M_ij^2)^(-1/4)
    mat_m = _bmm(x, jnp.swapaxes(x, -2, -1), use_bf16)
    s = jnp.power(jnp.maximum(jnp.sum(mat_m * mat_m, axis=-1, keepdims=True), 1e-30), -0.25)
    x = x * s
    a = mat_m * (s * jnp.swapaxes(s, -2, -1))

    # 3) Tight Schatten-8 / Gershgorin-2 upper bound reusing A^2 (zero extra matmuls)
    a_frob = jnp.maximum(
        jnp.sqrt(jnp.maximum(jnp.sum(a * a, axis=(-2, -1), keepdims=True), 0.0) + 1e-30),
        1e-30,
    )
    an = a / a_frob
    an2 = _bmm(an, an, use_bf16)

    ub_frob8 = jnp.sqrt(
        jnp.sqrt(jnp.maximum(jnp.sum(an2 * an2, axis=(-2, -1), keepdims=True), 0.0) + 1e-30)
        + 1e-30
    )
    ub_gersh2 = jnp.sqrt(
        jnp.maximum(
            jnp.max(jnp.sum(jnp.abs(an2), axis=-1, keepdims=True), axis=-2, keepdims=True),
            0.0,
        )
        + 1e-30
    )
    lam_ub = jnp.maximum(a_frob * jnp.minimum(ub_frob8, ub_gersh2), 1e-30)

    inv_lam = 1.0 / lam_ub
    x = x * jnp.sqrt(jnp.maximum(inv_lam, 0.0) + 1e-30)
    a = a * inv_lam
    a2 = an2 * jnp.square(a_frob * inv_lam)

    # 4) Staged Zolotarev-Remez quintic iterations
    coeffs = _get_ns_coeffs(steps)
    for idx, (c_a, c_b, c_c) in enumerate(coeffs):
        if idx == 0:
            b_poly = c_b * a + c_c * a2
            x = c_a * x + _bmm(b_poly, x, use_bf16)
        else:
            a = _bmm(x, jnp.swapaxes(x, -2, -1), use_bf16)
            b_poly = c_b * a + c_c * _bmm(a, a, use_bf16)
            x = c_a * x + _bmm(b_poly, x, use_bf16)

    if transposed:
        x = jnp.swapaxes(x, -2, -1)
    return x[0] if was_2d else x


def classify_param(path_str: str, arr: Any) -> str:
    """
    Route a parameter leaf to `"matrix"`, `"adam_decay"`, or `"adam_nodecay"`.

    - Norms (`rms_*`, `q_norm`, `k_norm`, `qk_norm`, `ln_*`, `norm`), Zipfian token
      embeddings (`tok_emb`, `embed`, `wte`, `wpe`), and 0D/1D arrays (`ndim < 2`)
      receive `"adam_nodecay"` (`wd = 0.0`).
    - Untied `lm_head`, routers, and auxiliary heads (`ace`, `fsp`, `jepa`, `pool_`)
      with `ndim >= 2` receive `"adam_decay"`.
    - Hidden 2D and stacked 3D (`ndim in (2, 3)`) weight matrices receive `"matrix"`.
    """
    ln = path_str.lower()
    is_norm = (
        ("rms" in ln)
        or ("q_norm" in ln)
        or ("k_norm" in ln)
        or ("qk_norm" in ln)
        or ("ln_" in ln)
        or ("layernorm" in ln)
        or ("norm" in ln)
    )
    is_embed = (
        ("tok_emb" in ln)
        or ("embed" in ln)
        or ("wte" in ln)
        or ("wpe" in ln)
    )
    if is_norm or is_embed or arr.ndim < 2:
        return "adam_nodecay"

    is_zipf_or_aux = (
        ("lm_head" in ln)
        or ("router" in ln)
        or ("ace" in ln)
        or ("fsp" in ln)
        or ("jepa" in ln)
        or ("pool_" in ln)
    )
    if not is_zipf_or_aux and arr.ndim in (2, 3):
        return "matrix"
    return "adam_decay"


def _row_v_shape(shape: Tuple[int, ...], weight_layout: str) -> Tuple[int, ...]:
    if weight_layout == "in_out":
        return shape[:-2] + (1, shape[-1])
    if weight_layout == "out_in":
        return shape[:-1] + (1,)
    raise ValueError(f"Unknown weight_layout: {weight_layout!r} (expected 'in_out' or 'out_in')")


def init_state(
    params: Any,
    cfg: Optional[TurboMuonConfig] = None,
) -> Dict[str, Any]:
    """
    Initialize TurboMuon-NS3 optimizer state for an arbitrary parameter PyTree.

    - `"matrix"` leaves: BF16 momentum (`mom`) + FP32 output-neuron variance (`row_v`).
    - `"adam_decay"` / `"adam_nodecay"` leaves: FP32 first/second moments (`m`, `v`).
    """
    if cfg is None:
        cfg = TurboMuonConfig()
    paths_params, _ = jax.tree_util.tree_flatten_with_path(params)
    leaf_states: List[Dict[str, jax.Array]] = []

    for path, p in paths_params:
        role = classify_param(_leaf_path_str(path), p)
        if role == "matrix":
            rv_shape = _row_v_shape(tuple(int(d) for d in p.shape), cfg.weight_layout)
            leaf_states.append(
                {
                    "mom": jnp.zeros_like(p, dtype=jnp.bfloat16),
                    "row_v": jnp.zeros(rv_shape, dtype=jnp.float32),
                }
            )
        else:
            leaf_states.append(
                {
                    "m": jnp.zeros_like(p, dtype=jnp.float32),
                    "v": jnp.zeros_like(p, dtype=jnp.float32),
                }
            )

    return {
        "step": jnp.asarray(0, dtype=jnp.int32),
        "leaves": leaf_states,
    }


def exact_polar_ns_flops(
    params: Any,
    cfg: Optional[TurboMuonConfig] = None,
) -> float:
    """
    Exact Polar-NS3 matmul FLOPs per optimizer step across all `"matrix"` leaves.

    Because Step 1 fuses Row-AOL and Schatten-8/Gershgorin-2 bounds directly into
    `M = X X^T` and `A^2`, the matmul cost per `[r, c]` matrix (`m = min(r, c)`,
    `n = max(r, c)`) is `K * (4 * m^2 * n + 2 * m^3)` for `K = cfg.ns_steps`.
    """
    steps = cfg if isinstance(cfg, int) else (cfg.ns_steps if cfg is not None else TurboMuonConfig().ns_steps)
    paths_params, _ = jax.tree_util.tree_flatten_with_path(params)
    total = 0.0
    for path, p in paths_params:
        if classify_param(_leaf_path_str(path), p) != "matrix":
            continue
        r, c = int(p.shape[-2]), int(p.shape[-1])
        cnt = 1 if p.ndim == 2 else int(p.shape[0])
        m, n = float(min(r, c)), float(max(r, c))
        total += float(cnt) * float(steps) * (4.0 * m * m * n + 2.0 * m * m * m)
    return total


def estimate_state_bytes(
    params: Any,
    cfg: Optional[TurboMuonConfig] = None,
) -> int:
    """
    Exact optimizer state footprint in bytes for `init_state(params, cfg)`.

    - Matrix leaves: `2 * numel` bytes (`mom` BF16) + `4 * row_v_numel` bytes (`row_v` FP32).
    - AdamW leaves: `8 * numel` bytes (`m` FP32 + `v` FP32).
    - Scalar step counter: `4` bytes (`int32`).
    """
    if cfg is None:
        cfg = TurboMuonConfig()
    paths_params, _ = jax.tree_util.tree_flatten_with_path(params)
    total = 4  # step: int32
    for path, p in paths_params:
        role = classify_param(_leaf_path_str(path), p)
        numel = int(p.size)
        if role == "matrix":
            rv_shape = _row_v_shape(tuple(int(d) for d in p.shape), cfg.weight_layout)
            rv_numel = math.prod(rv_shape)
            total += 2 * numel + 4 * rv_numel
        else:
            total += 8 * numel
    return total


def update(
    params: Any,
    grads: Any,
    state: Dict[str, Any],
    lr_scale: Any = 1.0,
    cfg: Optional[TurboMuonConfig] = None,
) -> Tuple[Any, Dict[str, Any], jax.Array]:
    """
    Execute one fused TurboMuon-NS3 + Hybrid AdamW step with canonical shape batching.

    Groups all `"matrix"` leaves by canonical `(min(r, c), max(r, c))` so 2D and
    stacked 3D matrices of matching canonical shape (including transposed counterparts
    such as SwiGLU `[d, d_ff]` and `[d_ff, d]`) run in a single batched `polar_ns3`
    call on TPU MXU.

    Returns `(new_params, new_state, grad_norm)`.
    """
    if cfg is None:
        cfg = TurboMuonConfig()
    if cfg.weight_layout not in ("in_out", "out_in"):
        raise ValueError(f"Unknown weight_layout: {cfg.weight_layout!r}")

    sq_norm = sum(
        (jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)),
        jnp.asarray(0.0, dtype=jnp.float32),
    )
    gnorm = jnp.sqrt(jnp.maximum(sq_norm, 1e-24))
    if cfg.grad_clip > 0.0:
        clip_coef = jnp.minimum(1.0, cfg.grad_clip / jnp.maximum(gnorm, 1e-12))
    else:
        clip_coef = jnp.asarray(1.0, dtype=jnp.float32)

    lr_scale_f = jnp.asarray(lr_scale, dtype=jnp.float32)
    step = state["step"] + 1
    step_f = step.astype(jnp.float32)
    lr_mat = cfg.lr_matrix * lr_scale_f
    lr_adm = cfg.lr_adam * lr_scale_f

    bc1 = 1.0 - jnp.power(cfg.adam_beta1, step_f)
    bc2 = 1.0 - jnp.power(cfg.adam_beta2, step_f)
    bc2_row = 1.0 - jnp.power(cfg.beta2_row, step_f)

    paths_params, treedef = jax.tree_util.tree_flatten_with_path(params)
    grads_flat = treedef.flatten_up_to(grads)
    old_leaves = state["leaves"]
    n_leaves = len(paths_params)

    new_params_flat: List[Optional[jax.Array]] = [None] * n_leaves
    new_leaves: List[Optional[Dict[str, jax.Array]]] = [None] * n_leaves

    canonical_groups: Dict[Tuple[int, int], List[Tuple[int, int, bool, bool]]] = {}
    mom_news: Dict[int, jax.Array] = {}
    staged_inputs: Dict[int, jax.Array] = {}

    for idx, ((path, p), g, st) in enumerate(zip(paths_params, grads_flat, old_leaves)):
        role = classify_param(_leaf_path_str(path), p)
        gf = g.astype(jnp.float32) * clip_coef
        pf = p.astype(jnp.float32)

        if role == "matrix":
            mom_prev = st["mom"].astype(jnp.float32)
            mom_new = cfg.beta1 * mom_prev + (1.0 - cfg.beta1) * gf
            g_nes = cfg.beta1 * mom_new + (1.0 - cfg.beta1) * gf
            mom_news[idx] = mom_new

            r, c = int(p.shape[-2]), int(p.shape[-1])
            canon = (min(r, c), max(r, c))
            is_2d = p.ndim == 2
            cnt = 1 if is_2d else int(p.shape[0])
            is_tr = r > c

            u3 = g_nes[None, :, :] if is_2d else g_nes
            if is_tr:
                u3 = jnp.swapaxes(u3, -2, -1)
            canonical_groups.setdefault(canon, []).append((idx, cnt, is_2d, is_tr))
            staged_inputs[idx] = u3
        else:
            m1 = cfg.adam_beta1 * st["m"] + (1.0 - cfg.adam_beta1) * gf
            v1 = cfg.adam_beta2 * st["v"] + (1.0 - cfg.adam_beta2) * (gf * gf)
            u_a = (m1 / bc1) / (jnp.sqrt(jnp.maximum(v1 / bc2, 0.0)) + cfg.adam_eps)
            wd = cfg.weight_decay if role == "adam_decay" else 0.0
            if wd > 0.0 and cfg.use_cwd:
                wd_mask = ((u_a * pf) > 0.0).astype(jnp.float32)
                p_upd = pf * (1.0 - lr_adm * wd * wd_mask) - lr_adm * u_a
            else:
                p_upd = pf * (1.0 - lr_adm * wd) - lr_adm * u_a
            new_params_flat[idx] = p_upd.astype(p.dtype)
            new_leaves[idx] = {"m": m1, "v": v1}

    row_axis = -2 if cfg.weight_layout == "in_out" else -1
    for _canon in sorted(canonical_groups.keys()):
        entries = canonical_groups[_canon]
        u_stack = jnp.concatenate([staged_inputs[idx] for idx, _, _, _ in entries], axis=0)
        ortho_stack = polar_ns3(u_stack, steps=cfg.ns_steps, use_bf16=cfg.use_bf16_mxu)

        cursor = 0
        for idx, cnt, is_2d, is_tr in entries:
            sl = ortho_stack[cursor : cursor + cnt]
            cursor += cnt
            if is_tr:
                sl = jnp.swapaxes(sl, -2, -1)
            u = sl[0] if is_2d else sl

            _, p = paths_params[idx]
            st = old_leaves[idx]
            pf = p.astype(jnp.float32)

            # NorMuon output-neuron row_v variance normalization
            row_sq = jnp.mean(u * u, axis=row_axis, keepdims=True)
            rv_new = cfg.beta2_row * st["row_v"] + (1.0 - cfg.beta2_row) * row_sq
            rv_hat = rv_new / bc2_row
            u = u / (jnp.sqrt(jnp.maximum(rv_hat, 1e-12)) + 1e-8)

            # Aspect-ratio RMS scaling matching Moonlight / TurboMuon
            r_dim, c_dim = float(p.shape[-2]), float(p.shape[-1])
            rms_tgt = cfg.rms_scale_factor * math.sqrt(
                max(r_dim, c_dim) / max(min(r_dim, c_dim), 1.0)
            )
            u_rms = jnp.sqrt(jnp.maximum(jnp.mean(u * u, axis=(-2, -1), keepdims=True), 1e-12))
            u = u * (rms_tgt / u_rms)

            if cfg.weight_decay > 0.0 and cfg.use_cwd:
                wd_mask = ((u * pf) > 0.0).astype(jnp.float32)
                p_upd = pf * (1.0 - lr_mat * cfg.weight_decay * wd_mask) - lr_mat * u
            else:
                p_upd = pf * (1.0 - lr_mat * cfg.weight_decay) - lr_mat * u

            new_params_flat[idx] = p_upd.astype(p.dtype)
            new_leaves[idx] = {
                "mom": mom_news[idx].astype(jnp.bfloat16),
                "row_v": rv_new,
            }

    return treedef.unflatten(new_params_flat), {"step": step, "leaves": new_leaves}, gnorm
