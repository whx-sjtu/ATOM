# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The greedy DSpark Markov block under TP in one launch (``ATOM_DSPARK_MARKOV_WALK``).

`KimiK3DSparkShardedHead._sample_block_sharded` walks the ``T`` block positions
with four launches a position (`dspark_markov_argmax_tp`: stage 1, stage 2, the
custom all-gather of each rank's ``(max, id)``, the gather of the winner). This
kernel walks all ``T`` in one persistent launch: one program a V tile of this
rank's vocab shard, as stage 1 tiles it, and a position is

1. the tile's biased logits and their (max, lowest id): stage 1's GEMV and
   epilogue (`_walk_logits` is `markov_logits_tile` with ``x_{k-1}`` in
   registers), published as one tagged word to this rank's tile slots;
2. program 0 waits for every tile's word, reduces them as stage 2 does
   (`argmax_lowest_id`, an all-miss row answering 0) and pushes this rank's
   ``(max, id)`` as one tagged word to its slot on every rank;
3. every program waits for all ranks' words and picks as
   `_argmax_gather_kernel` does (the lowest rank among equal maxima, the
   first NaN). Program 0 writes the id to ``out[:, k + 1]``; every program
   carries it to the next position in registers.

The same ids as the four-launch loop, bit for bit: the same tile GEMV (same
tiles, MFMA shape and K order), the same reductions on the same values.

Protocol. A word is ``(fp32 bits << 32) | (tag << 18) | id`` (ids < 2**18 - 1;
the tile sentinel is ``0x3FFFF``) written by one 64-bit atomic, so a reader
sees all of it or none. ``tag`` is the walk step (``epoch + k + 1``, the
epoch kept in this rank's workspace, ``T`` more each launch on every rank)
mod 2**14. Slots are double-buffered by the step's parity: no program or rank
can write step ``t + 2`` before every program of every rank read step ``t``
(that write needs this rank's step ``t + 1`` push, which needs every program
of this rank past its step ``t`` reads), so a slot holds step ``t`` or
``t - 2`` and an equal tag is exact. Waits poll this rank's own uncached
memory with relaxed system-scope atomics (a plain or volatile load in a spin
loop is the compiler's to cache or hoist: Triton 3.8 dropped `volatile` and
the walk hung); the only remote accesses are program 0's pushes. All ranks
launch it at the same point of the block (the call is TP-uniform), as they do
the all-gathers it replaces. Every program must be resident at once: the
caller keeps the grid within the CU count.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from atom.model_ops.dspark_markov_stage1 import (
    BLOCK_K,
    BLOCK_V,
    markov_launch_geometry,
)
from atom.model_ops.tile_argmax import argmax_lowest_id

logger = logging.getLogger("atom")

_ID_BITS = 18
_ID_MASK = (1 << _ID_BITS) - 1  # also the tile sentinel's code
_TAG_MASK = (1 << 14) - 1
_SENTINEL = 2147483647
# rows of one launch: one stage-1 row tile at its narrowest (16 rows, 4 warps)
MAX_ROWS = 16
_HEAD_WORDS = 64  # word 0: the epoch


@triton.jit
def _pack(val, idx, tag):
    lo = (tag << 18) | idx.to(tl.int64)
    return (val.to(tl.int32, bitcast=True).to(tl.int64) << 32) | lo


@triton.jit
def _val(word):
    return (word >> 32).to(tl.int32).to(tl.float32, bitcast=True)


@triton.jit
def _now(x):
    """The 100 MHz GPU real-time clock (``TRACE`` only)."""
    return tl.inline_asm_elementwise(
        "s_memrealtime $0\ns_waitcnt lgkmcnt(0)",
        "=s,s",
        [x],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _walk_logits(
    prev,
    base_ptr,
    w1_ptr,
    w2_ptr,
    offs_row,
    offs_v,
    row_mask,
    v_mask,
    rank,
    stride_base_row,
    stride_w1_vocab,
    stride_w2_vocab,
    vocab_offset,
    BLOCK_ROW: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """`markov_logits_tile` with ``prev`` in registers and no embed store."""
    acc = tl.zeros((BLOCK_ROW, BLOCK_V), dtype=tl.float32)
    for k in range(tl.cdiv(rank, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < rank
        embed = tl.load(
            w1_ptr + prev[:, None].to(tl.int64) * stride_w1_vocab + offs_k[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w2 = tl.load(
            w2_ptr
            + (vocab_offset + offs_v[None, :]).to(tl.int64) * stride_w2_vocab
            + offs_k[:, None],
            mask=v_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(embed, w2, acc)
    base = tl.load(
        base_ptr + offs_row[:, None].to(tl.int64) * stride_base_row + offs_v[None, :],
        mask=row_mask[:, None] & v_mask[None, :],
        other=0.0,
    )
    return tl.where(v_mask[None, :], base.to(tl.float32) + acc, float("-inf"))


@triton.jit
def _markov_walk_kernel(
    base_ptr,  # [B, T, V/tp] this rank's shard of the block's base logits
    anchor_ptr,  # [B] x_0
    out_ptr,  # [B, T + 1] ids: the anchors, then the block
    w1_ptr,
    w2_ptr,
    peers_ptr,  # [tp] int64: every rank's workspace address (uncached int64 words)
    trace_ptr,  # TRACE: int64 clock stamps
    tp_rank,
    num_rows,
    num_draft,
    vocab_size,
    rank,
    num_tiles,
    stride_base_row,
    stride_base_pos,
    stride_anchor,
    stride_out_row,
    stride_w1_vocab,
    stride_w2_vocab,
    vocab_offset,
    PART: tl.constexpr,  # word offsets of the tile slots and the mailbox
    MBOX: tl.constexpr,
    NR: tl.constexpr,
    NR_P2: tl.constexpr,
    MAXR: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_TILE: tl.constexpr,
    RANK_P2: tl.constexpr,
    W2_RESIDENT: tl.constexpr,
    TRACE: tl.constexpr,
):
    tile = tl.program_id(0)
    offs_row = tl.arange(0, BLOCK_ROW)
    row_mask = offs_row < num_rows
    offs_v = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = offs_v < vocab_size
    tiles = tl.arange(0, BLOCK_TILE)
    t_mask = tiles < num_tiles
    ranks = tl.arange(0, NR_P2)
    r_mask = ranks < NR
    # Raw addresses: off a pointer argument Triton 3.8 makes workspace reads
    # buffer loads and drops `volatile`.
    ws_ptr = tl.load(peers_ptr + tp_rank).to(tl.pointer_type(tl.int64))
    epoch = tl.load(ws_ptr, volatile=True, cache_modifier=".cv")
    prev = tl.load(anchor_ptr + offs_row * stride_anchor, mask=row_mask, other=0)
    if tile == 0:
        tl.store(
            out_ptr + offs_row * stride_out_row,
            prev.to(out_ptr.dtype.element_ty),
            mask=row_mask,
        )
    prev = prev.to(tl.int64)
    if W2_RESIDENT:
        # the tile's whole W2^T, read once for all T positions and held in
        # registers; one K = rank dot a position runs the same MFMAs in the
        # same K order as the BLOCK_K loop
        offs_r = tl.arange(0, RANK_P2)
        r_ok = offs_r < rank
        w2_all = tl.load(
            w2_ptr
            + (vocab_offset + offs_v[None, :]).to(tl.int64) * stride_w2_vocab
            + offs_r[:, None],
            mask=v_mask[None, :] & r_ok[:, None],
            other=0.0,
        )
    for k in range(num_draft):
        step = epoch + k + 1
        par = step & 1
        tag = step & 16383
        if TRACE:  # noqa: SIM102 -- a constexpr test, then a runtime one
            if tile == 0:
                tl.store(trace_ptr + k * 8, _now(tile))
        # 1. the tile: stage 1
        if W2_RESIDENT:
            embed = tl.load(
                w1_ptr + prev[:, None].to(tl.int64) * stride_w1_vocab + offs_r[None, :],
                mask=row_mask[:, None] & r_ok[None, :],
                other=0.0,
            )
            base = tl.load(
                base_ptr
                + k * stride_base_pos
                + offs_row[:, None].to(tl.int64) * stride_base_row
                + offs_v[None, :],
                mask=row_mask[:, None] & v_mask[None, :],
                other=0.0,
            )
            vals = tl.where(
                v_mask[None, :],
                base.to(tl.float32) + tl.dot(embed, w2_all),
                float("-inf"),
            )
        else:
            vals = _walk_logits(
                prev,
                base_ptr + k * stride_base_pos,
                w1_ptr,
                w2_ptr,
                offs_row,
                offs_v,
                row_mask,
                v_mask,
                rank,
                stride_base_row,
                stride_w1_vocab,
                stride_w2_vocab,
                vocab_offset,
                BLOCK_ROW,
                BLOCK_V,
                BLOCK_K,
            )
        tile_max, tile_idx = argmax_lowest_id(
            vals, offs_v[None, :], v_mask[None, :], 2147483647
        )
        if TRACE:
            tl.store(trace_ptr + num_draft * 8 + k * num_tiles + tile, _now(tile))
        code = tl.where(tile_idx != 2147483647, tile_idx + vocab_offset, 262143)
        tl.atomic_xchg(
            ws_ptr + PART + (par * num_tiles + tile) * MAXR + offs_row,
            _pack(tile_max, code, tag),
            mask=row_mask,
            sem="relaxed",
            scope="sys",
        )
        # 2. program 0: every tile's word, stage 2's pick, this rank's best to
        # every rank (polls are atomics: a compiler may not hoist or cache them)
        if tile == 0:
            slots = (
                ws_ptr
                + PART
                + (par * num_tiles + tiles[None, :]) * MAXR
                + offs_row[:, None]
            )
            live = row_mask[:, None] & t_mask[None, :]
            zero = tl.zeros([BLOCK_ROW, BLOCK_TILE], dtype=tl.int64)
            words = tl.atomic_add(slots, zero, mask=live, sem="relaxed", scope="sys")
            while tl.sum((live & (((words >> 18) & 16383) != tag)).to(tl.int32)) > 0:
                words = tl.atomic_add(
                    slots, zero, mask=live, sem="relaxed", scope="sys"
                )
            t_vals = tl.where(t_mask[None, :], _val(words), float("-inf"))
            t_ids = (words & 262143).to(tl.int32)
            t_ids = tl.where(t_mask[None, :] & (t_ids != 262143), t_ids, 2147483647)
            best, winner = argmax_lowest_id(t_vals, t_ids, t_mask[None, :], 2147483647)
            mine = _pack(best, tl.where(winner == 2147483647, 0, winner), tag)
            if TRACE:
                tl.store(trace_ptr + k * 8 + 2, _now(tile))
            for j in tl.static_range(NR):
                peer = tl.load(peers_ptr + j).to(tl.pointer_type(tl.int64))
                tl.atomic_xchg(
                    peer + MBOX + (par * NR + tp_rank) * MAXR + offs_row,
                    mine,
                    mask=row_mask,
                    sem="relaxed",
                    scope="sys",
                )
        if TRACE:  # noqa: SIM102 -- a constexpr test, then a runtime one
            if tile == 0:
                tl.store(trace_ptr + k * 8 + 3, _now(tile))
        # 3. every program: all ranks' words, `_argmax_gather_kernel`'s pick
        boxes = ws_ptr + MBOX + (par * NR + ranks[None, :]) * MAXR + offs_row[:, None]
        here = row_mask[:, None] & r_mask[None, :]
        none = tl.zeros([BLOCK_ROW, NR_P2], dtype=tl.int64)
        got = tl.atomic_add(boxes, none, mask=here, sem="relaxed", scope="sys")
        while tl.sum((here & (((got >> 18) & 16383) != tag)).to(tl.int32)) > 0:
            got = tl.atomic_add(boxes, none, mask=here, sem="relaxed", scope="sys")
        if TRACE:  # noqa: SIM102 -- a constexpr test, then a runtime one
            if tile == 0:
                tl.store(trace_ptr + k * 8 + 4, _now(tile))
        for j in tl.static_range(NR):
            word = tl.sum(tl.where(ranks[None, :] == j, got, 0), axis=1)
            val = _val(word)
            idx = word & 262143
            val_nan = val != val  # noqa: PLR0124 -- NaN test in Triton
            if j == 0:
                pick, pick_id, pick_nan = val, idx, val_nan
            else:
                take = (~pick_nan) & (val_nan | (val > pick))
                pick = tl.where(take, val, pick)
                pick_id = tl.where(take, idx, pick_id)
                pick_nan = pick_nan | val_nan
        if tile == 0:
            tl.store(
                out_ptr + offs_row * stride_out_row + (k + 1),
                pick_id.to(out_ptr.dtype.element_ty),
                mask=row_mask,
            )
        prev = pick_id
    if tile == 0:
        # every program read the epoch before its first tile word, which
        # this program waited for
        tl.atomic_xchg(ws_ptr, epoch + num_draft, sem="relaxed", scope="sys")


class MarkovWalkWorkspace:
    """Every TP rank's uncached walk workspace (`dcp_ops.PeerBuffers`), zeroed.
    Collective over ``tp_group``: every rank constructs it at the same point,
    outside graph capture. Raises ``RuntimeError`` on every rank when any rank
    cannot allocate or map it."""

    def __init__(self, tp_group, num_tiles: int):
        from atom.model_ops.dcp_ops import PeerBuffers

        self.ranks = tp_group.world_size
        self.num_tiles = num_tiles
        self.part = _HEAD_WORDS
        self.mbox = self.part + 2 * num_tiles * MAX_ROWS
        words = self.mbox + 2 * self.ranks * MAX_ROWS
        self.peer = PeerBuffers(tp_group, (words * 8,))
        self.rank = self.peer.rank
        self.words = self.peer.local(0, torch.int64)
        self.words.zero_()
        torch.cuda.synchronize()
        torch.distributed.barrier(group=self.peer.group)


def walk_applies(base_logits, out_ids, vocab_start, ws) -> bool:
    """Whether `markov_walk_tp` takes this block (TP-uniform: shapes only)."""
    bs, _, vocab = base_logits.shape
    return (
        1 <= bs <= MAX_ROWS
        and triton.cdiv(vocab, BLOCK_V) == ws.num_tiles
        and vocab_start + vocab < _ID_MASK
        and base_logits.stride(2) == 1
        and out_ids.stride(1) == 1
    )


def markov_walk_tp(
    base_logits,
    anchor_ids,
    out_ids,
    markov_w1,
    markov_w2,
    vocab_start,
    ws,
    w2_resident: bool = False,
    trace: torch.Tensor | None = None,
) -> None:
    """``out_ids`` ``[B, T + 1]``: ``anchor_ids``, then the T ids
    `dspark_markov_argmax_tp` would write, in one launch (the anchor copy
    included); see the module docstring. ``base_logits`` ``[B, T, V/tp]``:
    this rank's shard, vocab ids ``vocab_start ..``. Caller checks
    `walk_applies`."""
    bs, num_draft, vocab = base_logits.shape
    geo = markov_launch_geometry(bs, vocab)
    _markov_walk_kernel[(ws.num_tiles,)](
        base_logits,
        anchor_ids,
        out_ids,
        markov_w1,
        markov_w2,
        ws.peer.signal_tab,
        ws.peer.signal_tab if trace is None else trace,
        ws.rank,
        bs,
        num_draft,
        vocab,
        markov_w2.shape[1],
        ws.num_tiles,
        base_logits.stride(0),
        base_logits.stride(1),
        anchor_ids.stride(0),
        out_ids.stride(0),
        markov_w1.stride(0),
        markov_w2.stride(0),
        vocab_start,
        PART=ws.part,
        MBOX=ws.mbox,
        NR=ws.ranks,
        NR_P2=triton.next_power_of_2(ws.ranks),
        MAXR=MAX_ROWS,
        BLOCK_ROW=geo.block_row,
        BLOCK_V=BLOCK_V,
        BLOCK_K=BLOCK_K,
        BLOCK_TILE=triton.next_power_of_2(ws.num_tiles),
        RANK_P2=triton.next_power_of_2(markov_w2.shape[1]),
        W2_RESIDENT=w2_resident,
        TRACE=trace is not None,
        num_warps=geo.num_warps,
        num_stages=2,
    )


def make_walk_workspace(tp_group, vocab_shard: int):
    """The workspace, or None (logged) when the grid would not fit the GPU at
    once or the peer memory failed; the same answer on every rank."""
    num_tiles = triton.cdiv(vocab_shard, BLOCK_V)
    cus = torch.cuda.get_device_properties(torch.cuda.current_device())
    if num_tiles > cus.multi_processor_count:
        logger.warning(
            "ATOM_DSPARK_MARKOV_WALK: %d tiles over %d CUs; keeping the loop",
            num_tiles,
            cus.multi_processor_count,
        )
        return None
    try:
        return MarkovWalkWorkspace(tp_group, num_tiles)
    except RuntimeError as error:
        logger.warning("ATOM_DSPARK_MARKOV_WALK: %s; keeping the loop", error)
        return None
