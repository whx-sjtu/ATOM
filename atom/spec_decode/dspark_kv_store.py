# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modifications Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The DSpark GQA draft's K norm, RoPE and cache writes as one launch.

Adapted from vLLM's ``vllm/models/kimi_k3/amd/ops/ctx_kv_store.py``
(vllm-project/vllm 020490af, the ``VLLM_K31_BEAT_CTXKV`` lever, Apache-2.0):
one program a row normalizes K (FP32, rounded to the activation dtype after
the weight), rotates it NeoX-style (FP32 from the rounded normed K and the
cos / sin cache, rounded once) and writes K and V into each layer's cache at
the row's slot (negative slots skipped). ATOM's changes: the fp8 pool's
saturation and unit scale (`KimiK3DSparkGQAAttention._write_kv`), a flash
``[blocks, block, kv heads, head dim]`` K plane and V plane a layer, the
layers at one stride apart instead of a pointer argument each, and the block
pass's q heads normed and rotated in the same program.

Two callers (`kimi_k3_dspark_gqa`):

* the context rows (``ATOM_DSPARK_GQA_CTX_KV_FUSED``): a row is every layer's
  ``[k | v]``, one GEMM over the stacked k/v weight rows;
* the block pass (``ATOM_DSPARK_GQA_QKV_GLUE_FUSED``): a row is one layer's
  ``[q | k | v]``, q coming back normed and rotated.

Each value is the per-op chain's formula (RMSNorm, aiter's cached RoPE,
clamp, ``reshape_and_cache_flash``); only the norm's FP32 summation order can
differ from the kernel it replaces.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_rope(x, xp, w, wp, cos, sin, first, eps, HD: tl.constexpr, act: tl.constexpr):
    """RMSNorm of ``[H, HD]`` rows, then NeoX RoPE. ``xp`` / ``wp`` are the
    rotation partner's input and weight, normed with the same row scale."""
    r = tl.rsqrt(tl.sum(x * x, axis=1)[:, None] / HD + eps)
    xn = (x * r * w).to(act).to(tl.float32)
    xpn = (xp * r * wp).to(act).to(tl.float32)
    # aiter's op order: x0 * cos - x1 * sin, x1 * cos + x0 * sin
    return tl.where(first, xn * cos - xpn * sin, xn * cos + xpn * sin).to(act)


@triton.jit
def _to_cache(x, scale_ptr, fmax, FP8: tl.constexpr, out_ty: tl.constexpr):
    if FP8:
        # clamp (NaN passes), then reshape_and_cache_flash's x * (1 / scale)
        x = x.to(tl.float32)
        x = tl.where(x < -fmax, -fmax, tl.where(x > fmax, fmax, x))
        x = x * (1 / tl.load(scale_ptr))
    return x.to(out_ty)


@triton.jit
def _norm_rope_store_kernel(
    x_ptr,
    x_stride,
    pos_ptr,
    slot_ptr,
    qw_ptr,
    q_out_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    cs_stride,
    kc_ptr,
    k_scale_ptr,
    v_scale_ptr,
    c_layer,
    c_v,
    c_blk,
    c_tok,
    c_head,
    block_size,
    eps,
    fmax,
    L: tl.constexpr,
    NQ: tl.constexpr,
    NQ_P2: tl.constexpr,
    NKV: tl.constexpr,
    HD: tl.constexpr,
    FP8: tl.constexpr,
):
    t = tl.program_id(0)
    d = tl.arange(0, HD)[None, :]
    HALF: tl.constexpr = HD // 2
    pd = (d + HALF) % HD
    first = d < HALF
    act = x_ptr.dtype.element_ty
    out_ty = kc_ptr.dtype.element_ty
    pos = tl.load(pos_ptr + t).to(tl.int64)
    cos = tl.load(cos_ptr + pos * cs_stride + d % HALF).to(tl.float32)
    sin = tl.load(sin_ptr + pos * cs_stride + d % HALF).to(tl.float32)
    row = x_ptr + t.to(tl.int64) * x_stride

    if NQ > 0:
        hq = tl.arange(0, NQ_P2)[:, None]
        mq = (hq < NQ) & (d >= 0)
        q = tl.load(row + hq * HD + d, mask=mq, other=0.0).to(tl.float32)
        qp = tl.load(row + hq * HD + pd, mask=mq, other=0.0).to(tl.float32)
        w = tl.load(qw_ptr + d).to(tl.float32)
        wp = tl.load(qw_ptr + pd).to(tl.float32)
        q = _norm_rope(q, qp, w, wp, cos, sin, first, eps, HD, act)
        tl.store(q_out_ptr + t.to(tl.int64) * (NQ * HD) + hq * HD + d, q, mask=mq)

    slot = tl.load(slot_ptr + t).to(tl.int64)
    h = tl.arange(0, NKV)[:, None]
    ok = (slot >= 0) & (h >= 0) & (d >= 0)
    slot = tl.maximum(slot, 0)
    dst0 = kc_ptr + (slot // block_size) * c_blk + (slot % block_size) * c_tok
    dst0 = dst0 + h * c_head + d
    for layer in tl.static_range(L):
        src = row + NQ * HD + layer * (2 * NKV * HD) + h * HD
        k = tl.load(src + d).to(tl.float32)
        kp = tl.load(src + pd).to(tl.float32)
        v = tl.load(src + NKV * HD + d)
        w = tl.load(kw_ptr + layer * HD + d).to(tl.float32)
        wp = tl.load(kw_ptr + layer * HD + pd).to(tl.float32)
        k = _norm_rope(k, kp, w, wp, cos, sin, first, eps, HD, act)
        # int64: the ring's planes sit gigabytes apart
        dst = dst0 + layer * c_layer.to(tl.int64)
        tl.store(dst, _to_cache(k, k_scale_ptr, fmax, FP8, out_ty), mask=ok)
        tl.store(
            dst + c_v.to(tl.int64),
            _to_cache(v, v_scale_ptr, fmax, FP8, out_ty),
            mask=ok,
        )


class CacheLayout(NamedTuple):
    """Where `norm_rope_store` writes: layer 0's K plane and every other
    plane's element offset from it."""

    k0: torch.Tensor
    c_layer: int
    c_v: int
    k_scale: torch.Tensor | None
    v_scale: torch.Tensor | None


_FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)


def cache_layout(bindings, num_kv_heads: int, head_dim: int):
    """``(CacheLayout, None)`` for the layers' bound caches, or ``(None, why
    not)``. Every K / V plane a flash ``[blocks, block, kv heads, head dim]``
    view of one shape, strides and dtype, the layers' K planes one stride
    apart and each V plane one fixed offset past its K (the window ring's)."""
    k0 = bindings[0].k_cache
    if k0.dim() != 4 or tuple(k0.shape[2:]) != (num_kv_heads, head_dim):
        return None, f"cache shape {tuple(k0.shape)}"
    if k0.dtype not in _FP8 + (torch.bfloat16, torch.float16):
        return None, f"cache dtype {k0.dtype}"
    if k0.stride(3) != 1:
        return None, "head dim not contiguous"
    size = k0.element_size()
    base = k0.data_ptr()
    c_layer = c_v = None
    for i, b in enumerate(bindings):
        for c in (b.k_cache, b.v_cache):
            if (c.shape, c.stride(), c.dtype) != (k0.shape, k0.stride(), k0.dtype):
                return None, "planes differ in shape, strides or dtype"
        k_off, v_off = (b.k_cache.data_ptr() - base, b.v_cache.data_ptr() - base)
        if k_off % size or v_off % size:
            return None, "plane offsets not whole elements"
        k_off, v_off = k_off // size, v_off // size
        if i == 1:
            c_layer = k_off
        if (c_layer or 0) * i != k_off:
            return None, "layers not one stride apart"
        if c_v is None:
            c_v = v_off - k_off
        if v_off - k_off != c_v:
            return None, "V planes not one offset past K"
    fp8 = k0.dtype in _FP8
    if fp8 and any(
        s is None or s.numel() != 1 or s.dtype != torch.float32
        for b in bindings
        for s in (b.k_scale, b.v_scale)
    ):
        return None, "fp8 cache without one float32 scale"
    if fp8 and any(
        b.k_scale is not bindings[0].k_scale or b.v_scale is not bindings[0].v_scale
        for b in bindings
    ):
        return None, "layers' scales differ"
    return (
        CacheLayout(
            k0,
            c_layer or 0,
            c_v,
            bindings[0].k_scale if fp8 else None,
            bindings[0].v_scale if fp8 else None,
        ),
        None,
    )


def norm_rope_store(
    x: torch.Tensor,  # [N, (NQ +) L * 2 * NKV * HD] rows: [q |] L x [k | v]
    positions: torch.Tensor,  # [N] RoPE positions, inside the cos / sin cache
    slots: torch.Tensor,  # [N] cache slots, < 0 not written
    k_weight: torch.Tensor,  # [L, HD] the layers' K norm weights
    eps: float,
    cos_cache: torch.Tensor,  # aiter RotaryEmbedding's, [positions, ..., HD / 2]
    sin_cache: torch.Tensor,
    layout: CacheLayout,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    q_weight: torch.Tensor | None = None,  # [HD]: x's rows lead with q heads
    num_q_heads: int = 0,
) -> torch.Tensor | None:
    """K / V of every layer normed, rotated and written; with ``q_weight``,
    the rows' q heads normed and rotated into a new ``[N, NQ * HD]``."""
    n = x.shape[0]
    nq = num_q_heads if q_weight is not None else 0
    width = (nq + 2 * num_layers * num_kv_heads) * head_dim
    if x.dim() != 2 or x.shape[1] != width or x.stride(1) != 1:
        raise ValueError(f"rows {tuple(x.shape)} / {x.stride()}, want [N, {width}]")
    if head_dim & (head_dim - 1) or num_kv_heads & (num_kv_heads - 1):
        raise ValueError("head dim and kv heads must be powers of 2")
    if k_weight.shape[-1] != head_dim or not k_weight.is_contiguous():
        raise ValueError(f"K norm weights {tuple(k_weight.shape)}")
    if cos_cache.shape[-1] * 2 != head_dim or not cos_cache.is_contiguous():
        raise ValueError(f"RoPE cache {tuple(cos_cache.shape)}: full NeoX only")
    q_out = x.new_empty((n, nq * head_dim)) if nq else None
    if n == 0:
        return q_out
    k0 = layout.k0
    fp8 = k0.dtype in _FP8
    _norm_rope_store_kernel[(n,)](
        x,
        x.stride(0),
        positions,
        slots,
        q_weight if nq else k_weight,
        q_out if nq else x,
        k_weight,
        cos_cache,
        sin_cache,
        cos_cache.stride(0),
        k0,
        layout.k_scale if fp8 else k_weight,
        layout.v_scale if fp8 else k_weight,
        layout.c_layer,
        layout.c_v,
        k0.stride(0),
        k0.stride(1),
        k0.stride(2),
        k0.shape[1],
        float(eps),
        float(torch.finfo(k0.dtype).max) if fp8 else 0.0,
        L=num_layers,
        NQ=nq,
        NQ_P2=triton.next_power_of_2(max(nq, 1)),
        NKV=num_kv_heads,
        HD=head_dim,
        FP8=fp8,
        num_warps=1,
    )
    return q_out
