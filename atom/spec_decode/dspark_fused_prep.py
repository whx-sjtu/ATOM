# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The DSpark window-ring draft's per-step prep in fewer launches
(``ATOM_DSPARK_FUSED_DRAFT_PREP``).

Between two target decodes at small batch the released Kimi-K3.1 draft runs
chains of tiny torch launches, each a few microseconds on an otherwise idle
GPU (the host is a step ahead, so the GPU time is the cost):

* the block's ring metadata, `_build_paged_block_metadata`'s ring branch
  under the FlyDSL read (block positions, context lengths,
  `ring_block_slots`, the block rows' tag clear, `ring_window_avail`,
  `fill_ring_shifted`): 54 launches at B1, one here;
* the context rows' tag write after `write_context_kv`: 5 launches, one here;
* the fp8 saturation of K and V before each draft layer's cache write, on
  the context write and in the block pass: 2 launches a layer, one here.

Integer arithmetic and a clamp: every value written is the torch chain's,
bit for bit (`tests/test_dspark_fused_prep.py`).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _floor_mod(x, m):
    # torch.remainder's sign whatever `%` lowers to
    r = x % m
    return tl.where(r < 0, r + m, r)


@triton.jit(do_not_specialize=["scheduled_bs", "dump"])
def _ring_block_meta_kernel(
    anchor_ptr,  # [bs] each request's last context position
    row_slots_ptr,  # [bs] int32 state slot, -1 for none
    block_pos_ptr,  # [bs, T] int64 out
    slots_ptr,  # [bs, T] int64 out: the block rows' ring slots
    ctx_lens_ptr,  # [bs] int32 out
    tag_ptr,  # int32 tag store: [slots, R] then the dump element
    seq_lens_ptr,  # [bs] int32 out
    kmin_ptr,  # [bs] int32 out
    tables_ptr,  # [bs, NCOL] int32 out
    scheduled_bs,
    dump,
    T: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    PAGES: tl.constexpr,
    NCOL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """One request of the ring branch's torch chain, value for value."""
    b = tl.program_id(0)
    a = tl.load(anchor_ptr + b).to(tl.int64)
    s = tl.load(row_slots_ptr + b).to(tl.int64)
    pad = (s < 0) | (b >= scheduled_bs)
    sc = tl.maximum(s, 0)

    # ring_window_avail, read before this row's tag clear below. The torch
    # chain clears first, but no read meets a clear: a row's window keys and
    # its block rows are < R apart (checked by the caller), and other
    # requests clear in their own slots. A pad or slotless row reads slot 0,
    # and its kmin is masked.
    lo = tl.maximum(a + 2 - W, 0)
    j = tl.arange(0, BLOCK_W)
    rp = lo + j
    jm = j < W - 1
    have = tl.load(tag_ptr + sc * R + _floor_mod(rp, R), mask=jm, other=0)
    missing = jm & (have.to(tl.int64) != rp) & (rp <= a)
    last_missing = tl.max(tl.where(missing, rp, -1), axis=0)
    avail = tl.maximum(last_missing + 1, lo)

    # block positions, context length, ring_block_slots, the tags' clear
    t = tl.arange(0, BLOCK_T)
    tm = t < T
    pos = a + (t + 1).to(tl.int64)
    tl.store(block_pos_ptr + b * T + t, pos, mask=tm)
    tl.store(ctx_lens_ptr + b, (a + (1 + T)).to(tl.int32))
    slot = tl.where(pad, -1, s * R + _floor_mod(pos, R))
    tl.store(slots_ptr + b * T + t, slot, mask=tm)
    clear = tl.full([BLOCK_T], -1, tl.int32)
    tl.store(tag_ptr + tl.where(slot >= 0, slot, dump), clear, mask=tm)

    # fill_ring_shifted: row 0 sits at a + 1, row T - 1 at a + T
    shift = (lo // R) * R
    tl.store(seq_lens_ptr + b, tl.where(pad, 0, a + (T + 1) - shift).to(tl.int32))
    tl.store(kmin_ptr + b, tl.where(pad, 0, avail - shift).to(tl.int32))
    c = tl.arange(0, BLOCK_C)
    tb = tl.where(pad, 0, sc * PAGES + (c % PAGES))
    tl.store(tables_ptr + b * NCOL + c, tb.to(tl.int32), mask=c < NCOL)


def fill_ring_block_fused(
    row_slots: torch.Tensor,  # [bs] int32
    anchors: torch.Tensor,  # [bs]
    block_positions: torch.Tensor,  # [bs, T] int64 out
    slots: torch.Tensor,  # [bs, T] int64 out
    ctx_lens: torch.Tensor,  # [bs] int32 out
    scheduled_bs: int,
    tags: torch.Tensor,  # [slots, R] int32, the head of tag_store
    tag_store: torch.Tensor,  # tags' flat storage, one dump element past them
    window: int,
    page_tokens: int,
    seq_lens: torch.Tensor,  # [>= bs] int32 out
    kmin: torch.Tensor,  # [>= bs] int32 out
    tables: torch.Tensor,  # [>= bs, NCOL] int32 out
) -> None:
    """`ctx_lens = anchors + 1 + T`, `block_positions = anchors + 1..T`,
    `ring_block_slots`, the tag clear, `ring_window_avail` and
    `fill_ring_shifted` in one launch, one program a request."""
    bs, T = block_positions.shape
    R = tags.shape[1]
    ncol = tables.shape[1]
    if R <= window + T - 2:
        # The kernel reads a row's window before clearing its block rows.
        raise ValueError(f"ring of {R} tokens under window {window} + {T} rows")
    if tags.data_ptr() != tag_store.data_ptr() or not tags.is_contiguous():
        raise ValueError("tags must be the contiguous head of tag_store")
    for name, x in (
        ("block_positions", block_positions),
        ("slots", slots),
        ("tables", tables),
    ):
        if not x.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if bs == 0:
        return
    _ring_block_meta_kernel[(bs,)](
        anchors,
        row_slots,
        block_positions,
        slots,
        ctx_lens,
        tag_store,
        seq_lens,
        kmin,
        tables,
        scheduled_bs,
        tag_store.shape[0] - 1,
        T=T,
        R=R,
        W=window,
        PAGES=R // page_tokens,
        NCOL=ncol,
        BLOCK_T=triton.next_power_of_2(T),
        BLOCK_W=triton.next_power_of_2(window - 1),
        BLOCK_C=triton.next_power_of_2(ncol),
    )


@triton.jit(do_not_specialize=["n", "dump"])
def _ring_tag_write_kernel(tag_ptr, slots_ptr, pos_ptr, n, dump, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    s = tl.load(slots_ptr + i, mask=m, other=-1)
    p = tl.load(pos_ptr + i, mask=m, other=0)
    tl.store(tag_ptr + tl.where(s >= 0, s, dump), p.to(tl.int32), mask=m)


def write_ring_tags(
    tag_store: torch.Tensor, slots: torch.Tensor, positions: torch.Tensor
) -> None:
    """`tag_store.index_copy_(0, where(slots >= 0, slots, dump),
    positions.to(int32))` in one launch."""
    n = slots.shape[0]
    if positions.shape != (n,):
        raise ValueError(
            f"slots {tuple(slots.shape)} / positions {tuple(positions.shape)}"
        )
    if n:
        # One block size, so a new prefill length never compiles mid-serve.
        _ring_tag_write_kernel[(triton.cdiv(n, 1024),)](
            tag_store,
            slots.contiguous(),
            positions.contiguous(),
            n,
            tag_store.shape[0] - 1,
            BLOCK=1024,
        )


@triton.jit
def _saturate(x, fmax):
    # torch.clamp's: a NaN passes through. In fp32, exact both ways for a
    # bf16 / fp16 x and a representable fmax.
    x = x.to(tl.float32)
    return tl.where(x < -fmax, -fmax, tl.where(x > fmax, fmax, x))


@triton.jit(do_not_specialize=["rows_k", "rows_v", "ck", "cv", "sk", "sv"])
def _saturate_kv_kernel(
    k_ptr,
    v_ptr,
    ko_ptr,
    vo_ptr,
    rows_k,
    rows_v,
    ck,
    cv,
    sk,
    sv,
    fmax,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    mk = c < tl.where(r < rows_k, ck, 0)
    k = tl.load(k_ptr + r * sk + c, mask=mk)
    tl.store(
        ko_ptr + r * ck + c, _saturate(k, fmax).to(ko_ptr.dtype.element_ty), mask=mk
    )
    mv = c < tl.where(r < rows_v, cv, 0)
    v = tl.load(v_ptr + r * sv + c, mask=mv)
    tl.store(
        vo_ptr + r * cv + c, _saturate(v, fmax).to(vo_ptr.dtype.element_ty), mask=mv
    )


def _rows(x: torch.Tensor) -> torch.Tensor | None:
    """``x`` as ``[rows, last dim]`` without a copy, or None."""
    try:
        x2 = x.view(-1, x.shape[-1])
    except RuntimeError:
        return None
    return x2 if x2.stride(-1) == 1 else None


def saturate_kv(
    k: torch.Tensor, v: torch.Tensor, fmax: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``k.clamp(-fmax, fmax), v.clamp(-fmax, fmax)`` in one launch, into new
    contiguous tensors of their shapes; two torch clamps where either is not
    rows of unit stride."""
    k2, v2 = _rows(k), _rows(v)
    if k2 is None or v2 is None:
        return k.clamp(-fmax, fmax), v.clamp(-fmax, fmax)
    ko = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    vo = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    rows = max(k2.shape[0], v2.shape[0])
    if rows:
        _saturate_kv_kernel[(rows,)](
            k2,
            v2,
            ko,
            vo,
            k2.shape[0],
            v2.shape[0],
            k2.shape[1],
            v2.shape[1],
            k2.stride(0),
            v2.stride(0),
            float(fmax),
            BLOCK=triton.next_power_of_2(max(k2.shape[1], v2.shape[1])),
        )
    return ko, vo
