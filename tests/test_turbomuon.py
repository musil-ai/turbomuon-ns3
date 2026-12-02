"""Unit tests for the standalone TurboMuon-NS3 JAX/XLA optimizer."""

from __future__ import annotations

import math
import unittest
from typing import Any, Dict, Tuple
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from turbomuon_ns3 import (
    TURBO_NS3_COEFFS,
    TurboMuonConfig,
    classify_param,
    estimate_state_bytes,
    exact_polar_ns_flops,
    init_state,
    polar_ns3,
    update,
)


def _ortho_residual(u: jax.Array) -> float:
    """Compute ||U U^T - I_m||_F / sqrt(m) (or ||U^T U - I_m||_F / sqrt(m) if tall)."""
    r, c = u.shape[-2], u.shape[-1]
    m = min(r, c)
    gram = (
        jnp.matmul(u, jnp.swapaxes(u, -2, -1))
        if r <= c
        else jnp.matmul(jnp.swapaxes(u, -2, -1), u)
    )
    eye = jnp.eye(m, dtype=jnp.float32)
    if u.ndim == 3:
        eye = eye[None, :, :]
        diff = gram - eye
        errs = jnp.linalg.norm(diff, axis=(-2, -1)) / math.sqrt(float(m))
        return float(jnp.max(errs))
    return float(jnp.linalg.norm(gram - eye) / math.sqrt(float(m)))


def _make_conditioned_square(key: jax.Array, n: int, kappa: float) -> jax.Array:
    k1, k2 = jax.random.split(key)
    q1, _ = jnp.linalg.qr(jax.random.normal(k1, (n, n)))
    q2, _ = jnp.linalg.qr(jax.random.normal(k2, (n, n)))
    s = jnp.geomspace(1.0, 1.0 / kappa, n)
    return (q1 * s[None, :]) @ q2.T


def _adamw_step(
    params: Any,
    grads: Any,
    m_state: Any,
    v_state: Any,
    step: jax.Array,
    lr: float = 1.5e-3,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    wd: float = 0.05,
    grad_clip: float = 1.0,
) -> Tuple[Any, Any, Any, jax.Array]:
    sq_norm = sum(
        (jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)),
        jnp.asarray(0.0, dtype=jnp.float32),
    )
    gnorm = jnp.sqrt(jnp.maximum(sq_norm, 1e-24))
    clip = jnp.minimum(1.0, grad_clip / jnp.maximum(gnorm, 1e-12))

    next_step = step + 1
    sf = next_step.astype(jnp.float32)
    bc1 = 1.0 - jnp.power(beta1, sf)
    bc2 = 1.0 - jnp.power(beta2, sf)

    paths_params, treedef = jax.tree_util.tree_flatten_with_path(params)
    grads_flat = treedef.flatten_up_to(grads)
    m_flat = treedef.flatten_up_to(m_state)
    v_flat = treedef.flatten_up_to(v_state)

    new_p, new_m, new_v = [], [], []
    for (path, p), g, m0, v0 in zip(paths_params, grads_flat, m_flat, v_flat):
        pstr = ".".join(str(getattr(k, "key", k)) for k in path)
        role = classify_param(pstr, p)
        gf = g.astype(jnp.float32) * clip
        pf = p.astype(jnp.float32)
        m1 = beta1 * m0 + (1.0 - beta1) * gf
        v1 = beta2 * v0 + (1.0 - beta2) * (gf * gf)
        upd = (m1 / bc1) / (jnp.sqrt(jnp.maximum(v1 / bc2, 0.0)) + eps)
        w_d = 0.0 if role == "adam_nodecay" else wd
        new_p.append((pf * (1.0 - lr * w_d) - lr * upd).astype(p.dtype))
        new_m.append(m1)
        new_v.append(v1)
    return treedef.unflatten(new_p), treedef.unflatten(new_m), treedef.unflatten(new_v), next_step


def _init_tiny_lm(key: jax.Array, vocab: int = 64, d: int = 32, n_heads: int = 4, d_ff: int = 64, n_layers: int = 2) -> Dict[str, Any]:
    keys = jax.random.split(key, 12)
    hd = d // n_heads
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    inv_sqrt_ff = 1.0 / math.sqrt(float(d_ff))
    return {
        "tok_emb": jax.random.normal(keys[0], (vocab, d), dtype=jnp.float32) * 0.02,
        "layers": {
            "rms_attn": jnp.ones((n_layers, d), dtype=jnp.float32),
            "rms_mlp": jnp.ones((n_layers, d), dtype=jnp.float32),
            "q_norm": jnp.ones((n_layers, hd), dtype=jnp.float32),
            "k_norm": jnp.ones((n_layers, hd), dtype=jnp.float32),
            "wq": jax.random.normal(keys[1], (n_layers, d, d), dtype=jnp.float32) * inv_sqrt_d,
            "wk": jax.random.normal(keys[2], (n_layers, d, d), dtype=jnp.float32) * inv_sqrt_d,
            "wv": jax.random.normal(keys[3], (n_layers, d, d), dtype=jnp.float32) * inv_sqrt_d,
            "wo": jax.random.normal(keys[4], (n_layers, d, d), dtype=jnp.float32) * inv_sqrt_d,
            "w_gate": jax.random.normal(keys[5], (n_layers, d, d_ff), dtype=jnp.float32) * inv_sqrt_d,
            "w_up": jax.random.normal(keys[6], (n_layers, d, d_ff), dtype=jnp.float32) * inv_sqrt_d,
            "w_down": jax.random.normal(keys[7], (n_layers, d_ff, d), dtype=jnp.float32) * inv_sqrt_ff,
        },
        "rms_final": jnp.ones((d,), dtype=jnp.float32),
    }


def _rms_norm(x: jax.Array, w: jax.Array, eps: float = 1e-6) -> jax.Array:
    xf = x.astype(jnp.float32)
    rms = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * rms) * w.astype(jnp.float32)


def _tiny_lm_loss(params: Dict[str, Any], x_ids: jax.Array, y_ids: jax.Array, n_heads: int = 4) -> jax.Array:
    B, T = x_ids.shape
    x = params["tok_emb"][x_ids]
    D = x.shape[-1]
    hd = D // n_heads
    mask = jnp.tril(jnp.ones((T, T), dtype=bool))[None, None, :, :]
    layers = params["layers"]
    n_layers = layers["wq"].shape[0]
    scale = 1.0 / math.sqrt(float(hd))

    for idx in range(n_layers):
        h = _rms_norm(x, layers["rms_attn"][idx])
        q = _rms_norm((h @ layers["wq"][idx]).reshape(B, T, n_heads, hd), layers["q_norm"][idx]).transpose(0, 2, 1, 3)
        k = _rms_norm((h @ layers["wk"][idx]).reshape(B, T, n_heads, hd), layers["k_norm"][idx]).transpose(0, 2, 1, 3)
        v = (h @ layers["wv"][idx]).reshape(B, T, n_heads, hd).transpose(0, 2, 1, 3)
        scores = jnp.einsum("bhtd,bhsd->bhts", q, k) * scale
        scores = jnp.where(mask, scores, -1e9)
        probs = jax.nn.softmax(scores, axis=-1)
        attn_out = jnp.einsum("bhts,bhsd->bhtd", probs, v).transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + attn_out @ layers["wo"][idx]

        h2 = _rms_norm(x, layers["rms_mlp"][idx])
        mlp_act = jax.nn.silu(h2 @ layers["w_gate"][idx]) * (h2 @ layers["w_up"][idx])
        x = x + mlp_act @ layers["w_down"][idx]

    h_final = _rms_norm(x, params["rms_final"])
    logits = h_final @ params["tok_emb"].T
    lse = jax.scipy.special.logsumexp(logits, axis=-1)
    tgt = jnp.take_along_axis(logits, y_ids[:, :, None], axis=-1).squeeze(-1)
    return jnp.mean(lse - tgt)


class TestTurboMuonNS3(unittest.TestCase):
    def test_polar_ns3_svd_orthogonality_and_extreme_scales(self) -> None:
        self.assertEqual(len(TURBO_NS3_COEFFS), 3)
        key = jax.random.PRNGKey(17)

        # Square (moderate kappa=10, 20) and rectangular shapes, both BF16 MXU and FP32
        sq_10 = _make_conditioned_square(key, 64, kappa=10.0)
        sq_20 = _make_conditioned_square(jax.random.PRNGKey(18), 64, kappa=20.0)
        rect_wide = jax.random.normal(jax.random.PRNGKey(19), (64, 192))
        rect_tall = jax.random.normal(jax.random.PRNGKey(20), (192, 64))
        batch_3d = jax.random.normal(jax.random.PRNGKey(21), (4, 64, 192))

        for use_bf16 in (True, False):
            for name, mat in [
                ("sq_k10", sq_10),
                ("sq_k20", sq_20),
                ("rect_wide", rect_wide),
                ("rect_tall", rect_tall),
                ("batch_3d", batch_3d),
            ]:
                u = polar_ns3(mat, steps=3, use_bf16=use_bf16)
                self.assertEqual(u.shape, mat.shape, msg=name)
                self.assertFalse(bool(jnp.any(jnp.isnan(u))), msg=name)
                self.assertFalse(bool(jnp.any(jnp.isinf(u))), msg=name)
                err = _ortho_residual(u)
                self.assertLess(err, 0.08, msg=f"{name} bf16={use_bf16} err={err:.5f}")

        # Extreme small scale: 1e-18 (0 NaN + preserves orthogonality!)
        for name, mat in [("sq_tiny", sq_10 * 1e-18), ("rect_tiny", rect_wide * 1e-18)]:
            u_tiny = polar_ns3(mat, steps=3, use_bf16=True)
            self.assertFalse(bool(jnp.any(jnp.isnan(u_tiny))), msg=name)
            self.assertFalse(bool(jnp.any(jnp.isinf(u_tiny))), msg=name)
            self.assertLess(_ortho_residual(u_tiny), 0.08, msg=name)

        # Exact zero matrix: 0 NaN and 0 output
        u_zero = polar_ns3(jnp.zeros((32, 32), dtype=jnp.float32), steps=3, use_bf16=True)
        self.assertFalse(bool(jnp.any(jnp.isnan(u_zero))))
        self.assertEqual(float(jnp.max(jnp.abs(u_zero))), 0.0)

        # Extreme 1e6 outliers: 0 NaN, finite bounded polar output
        g_outlier = rect_wide.at[0, 0].set(1e6).at[1, 3].set(-1e6)
        u_out = polar_ns3(g_outlier, steps=3, use_bf16=True)
        self.assertFalse(bool(jnp.any(jnp.isnan(u_out))))
        self.assertFalse(bool(jnp.any(jnp.isinf(u_out))))
        self.assertLess(float(jnp.max(jnp.abs(u_out))), 2.0)

    def test_canonical_shape_batching_and_norm_nodecay(self) -> None:
        L, D, d_ff, hd, V, K = 4, 64, 192, 16, 256, 4
        key = jax.random.PRNGKey(7)
        params = {
            "tok_emb": jax.random.normal(key, (V, D)),
            "embed_pos": jax.random.normal(key, (32, D)),
            "lm_head": jax.random.normal(key, (D, V)),
            "ace_router": jax.random.normal(key, (D, K)),
            "w_proj": jax.random.normal(key, (D, D)),
            "ln_f": jnp.ones((D,)),
            "rms_final": jnp.ones((D,)),
            "layers": {
                "rms_attn": jnp.ones((L, D)),
                "rms_mlp": jnp.ones((L, D)),
                "q_norm": jnp.ones((L, hd)),
                "k_norm": jnp.ones((L, hd)),
                "wq": jax.random.normal(key, (L, D, D)),
                "wk": jax.random.normal(key, (L, D, D)),
                "wv": jax.random.normal(key, (L, D, D)),
                "wo": jax.random.normal(key, (L, D, D)),
                "w_gate": jax.random.normal(key, (L, D, d_ff)),
                "w_up": jax.random.normal(key, (L, D, d_ff)),
                "w_down": jax.random.normal(key, (L, d_ff, D)),
            },
        }

        # Verify strict parameter routing
        self.assertEqual(classify_param("tok_emb", params["tok_emb"]), "adam_nodecay")
        self.assertEqual(classify_param("embed_pos", params["embed_pos"]), "adam_nodecay")
        self.assertEqual(classify_param("layers.rms_attn", params["layers"]["rms_attn"]), "adam_nodecay")
        self.assertEqual(classify_param("layers.q_norm", params["layers"]["q_norm"]), "adam_nodecay")
        self.assertEqual(classify_param("layers.k_norm", params["layers"]["k_norm"]), "adam_nodecay")
        self.assertEqual(classify_param("ln_f", params["ln_f"]), "adam_nodecay")
        self.assertEqual(classify_param("rms_final", params["rms_final"]), "adam_nodecay")
        self.assertEqual(classify_param("lm_head", params["lm_head"]), "adam_decay")
        self.assertEqual(classify_param("ace_router", params["ace_router"]), "adam_decay")
        self.assertEqual(classify_param("w_proj", params["w_proj"]), "matrix")
        self.assertEqual(classify_param("layers.wq", params["layers"]["wq"]), "matrix")
        self.assertEqual(classify_param("layers.w_down", params["layers"]["w_down"]), "matrix")

        cfg = TurboMuonConfig(weight_decay=0.5)
        state = init_state(params, cfg)
        grads = jax.tree_util.tree_map(lambda p: jnp.ones_like(p) * 0.01, params)

        # Verify canonical shape batching collapses 18 matrix tensors into 2 polar_ns3 calls:
        #   1) (D, D): w_proj (1) + wq/wk/wv/wo (4*L) -> [4*L + 1, D, D]
        #   2) (D, d_ff): w_gate/w_up/w_down^T (3*L) -> [3*L, D, d_ff]
        with patch("turbomuon_ns3.optimizer.polar_ns3", wraps=polar_ns3) as mock_polar:
            new_params, new_state, gnorm = update(params, grads, state, 1.0, cfg)
            self.assertEqual(mock_polar.call_count, 2)
            batched_shapes = sorted(tuple(call.args[0].shape) for call in mock_polar.call_args_list)
            self.assertEqual(batched_shapes, [(3 * L, D, d_ff), (4 * L + 1, D, D)])
            self.assertGreater(float(gnorm), 0.0)
            self.assertEqual(int(new_state["step"]), 1)

        # Verify wd=0.0 on norms & embeddings (1) with zero gradients on fresh state
        # and (2) invariance between weight_decay=0.5 and weight_decay=0.0 on non-zero gradients.
        zero_grads = jax.tree_util.tree_map(jnp.zeros_like, params)
        new_p_zero, _, _ = update(params, zero_grads, state, 1.0, cfg)
        cfg_nowd = TurboMuonConfig(weight_decay=0.0)
        new_p_nowd, _, _ = update(params, grads, state, 1.0, cfg_nowd)
        for path_list in [
            ("tok_emb",),
            ("embed_pos",),
            ("ln_f",),
            ("rms_final",),
            ("layers", "rms_attn"),
            ("layers", "rms_mlp"),
            ("layers", "q_norm"),
            ("layers", "k_norm"),
        ]:
            old_v = params
            new_z_v = new_p_zero
            new_wd_v = new_params
            new_nowd_v = new_p_nowd
            for key_name in path_list:
                old_v = old_v[key_name]
                new_z_v = new_z_v[key_name]
                new_wd_v = new_wd_v[key_name]
                new_nowd_v = new_nowd_v[key_name]
            np.testing.assert_allclose(np.asarray(new_z_v), np.asarray(old_v), atol=0.0, rtol=0.0)
            np.testing.assert_allclose(np.asarray(new_wd_v), np.asarray(new_nowd_v), atol=0.0, rtol=0.0)

        # Meanwhile matrix and adam_decay params DO decay under zero gradients
        self.assertLess(
            float(jnp.linalg.norm(new_p_zero["ace_router"])),
            float(jnp.linalg.norm(params["ace_router"])),
        )
        self.assertLess(
            float(jnp.linalg.norm(new_p_zero["layers"]["wq"])),
            float(jnp.linalg.norm(params["layers"]["wq"])),
        )

        # Verify exact FLOPs calculation matches analytical formula
        expected_flops = (
            (4 * L + 1) * 3.0 * (4.0 * D**3 + 2.0 * D**3)
            + (3 * L) * 3.0 * (4.0 * D**2 * d_ff + 2.0 * D**3)
        )
        self.assertAlmostEqual(exact_polar_ns_flops(params, cfg), expected_flops, places=1)

    def test_state_memory_savings_vs_adamw(self) -> None:
        cfg = TurboMuonConfig()

        # 1) Hidden linear matrices alone (~25.2% of FP32 AdamW)
        hidden_only = {
            "layers": {
                "wq": jnp.zeros((6, 256, 256)),
                "wk": jnp.zeros((6, 256, 256)),
                "wv": jnp.zeros((6, 256, 256)),
                "wo": jnp.zeros((6, 256, 256)),
                "w_gate": jnp.zeros((6, 256, 768)),
                "w_up": jnp.zeros((6, 256, 768)),
                "w_down": jnp.zeros((6, 768, 256)),
            }
        }
        state_hidden = init_state(hidden_only, cfg)
        actual_hidden_bytes = sum(
            int(arr.size) * int(arr.dtype.itemsize)
            for arr in jax.tree_util.tree_leaves(state_hidden)
        )
        est_hidden_bytes = estimate_state_bytes(hidden_only, cfg)
        self.assertEqual(est_hidden_bytes, actual_hidden_bytes)

        adamw_hidden_bytes = 8 * sum(int(p.size) for p in jax.tree_util.tree_leaves(hidden_only)) + 4
        self.assertLess(est_hidden_bytes / adamw_hidden_bytes, 0.30)

        # 2) Realistic Transformer including Zipfian tok_emb + norms (< 55% of FP32 AdamW)
        full_model = _init_tiny_lm(jax.random.PRNGKey(0), vocab=2048, d=256, n_heads=4, d_ff=768, n_layers=6)
        est_full_bytes = estimate_state_bytes(full_model, cfg)
        actual_full_bytes = sum(
            int(arr.size) * int(arr.dtype.itemsize)
            for arr in jax.tree_util.tree_leaves(init_state(full_model, cfg))
        )
        self.assertEqual(est_full_bytes, actual_full_bytes)
        adamw_full_bytes = 8 * sum(int(p.size) for p in jax.tree_util.tree_leaves(full_model)) + 4
        self.assertLess(est_full_bytes / adamw_full_bytes, 0.55)

    def test_tiny_lm_convergence_vs_adamw(self) -> None:
        key = jax.random.PRNGKey(123)
        params0 = _init_tiny_lm(key, vocab=64, d=32, n_heads=4, d_ff=64, n_layers=2)

        # Synthetic deterministic sequence task (predict next token in shifted repeating motif)
        B, T, V = 8, 16, 64
        tokens = (jax.random.randint(jax.random.PRNGKey(1), (B, T + 1), 0, V) + jnp.arange(T + 1)[None, :]) % V
        base = jax.random.randint(jax.random.PRNGKey(2), (B, 4), 0, V)
        tokens = jnp.tile(base, (1, 5))[:, : T + 1]
        x_ids, y_ids = tokens[:, :-1], tokens[:, 1:]

        cfg = TurboMuonConfig(lr_matrix=1.5e-2, lr_adam=5e-3, weight_decay=0.01)

        @jax.jit
        def step_turbo(p, st, x, y):
            loss, grads = jax.value_and_grad(_tiny_lm_loss)(p, x, y)
            np_p, np_st, gnorm = update(p, grads, st, 1.0, cfg)
            return np_p, np_st, loss, gnorm

        @jax.jit
        def step_adamw(p, m, v, st_i, x, y):
            loss, grads = jax.value_and_grad(_tiny_lm_loss)(p, x, y)
            np_p, nm, nv, nst = _adamw_step(p, grads, m, v, st_i, lr=5e-3, wd=0.01)
            return np_p, nm, nv, nst, loss

        p_t = params0
        st_t = init_state(p_t, cfg)
        turbo_losses = []
        for _ in range(25):
            p_t, st_t, loss_t, gn_t = step_turbo(p_t, st_t, x_ids, y_ids)
            loss_val = float(loss_t)
            self.assertFalse(math.isnan(loss_val) or math.isinf(loss_val))
            self.assertFalse(math.isnan(float(gn_t)) or math.isinf(float(gn_t)))
            turbo_losses.append(loss_val)

        p_a = params0
        m_a = jax.tree_util.tree_map(lambda arr: jnp.zeros_like(arr, dtype=jnp.float32), p_a)
        v_a = jax.tree_util.tree_map(lambda arr: jnp.zeros_like(arr, dtype=jnp.float32), p_a)
        st_a = jnp.asarray(0, dtype=jnp.int32)
        adam_losses = []
        for _ in range(25):
            p_a, m_a, v_a, st_a, loss_a = step_adamw(p_a, m_a, v_a, st_a, x_ids, y_ids)
            adam_losses.append(float(loss_a))

        self.assertLess(turbo_losses[-1], 0.5 * turbo_losses[0])
        self.assertLessEqual(turbo_losses[-1], adam_losses[-1] + 0.15)


if __name__ == "__main__":
    unittest.main()
