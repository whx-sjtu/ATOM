# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Per-row page tables for a causal, sliding-window read of a DSpark block.

In a causal draft with window ``W``, block row ``i`` of request ``b`` sits at
position ``P = block_positions[b, i]`` and attends keys ``(P - W, P]``: the
context's last keys and the block's own rows up to itself (speculators'
``create_anchor_block_mask_mod``). The rows of one request see different
keys, so each row is its own one-query sequence for aiter
``unified_attention``, whose window mask at ``SLIDING_WINDOW = W`` admits keys
``[seq_len - W, seq_len)`` of a one-query sequence.

A row's table is its request's, cut to start at the entry holding the row's
first key and ``window_table_cols`` entries wide, and its length counts from
that entry. The kernel then walks at most ``W + E - 1`` keys per row whatever
the context length, and the rows' key bound is a deployment constant.

Pure torch, so the arithmetic is testable without the GPU stack.
"""

from __future__ import annotations

import torch


def window_table_cols(window: int, entry_tokens: int) -> int:
    """Entries a row's table needs: ``window`` keys starting anywhere inside
    an entry of ``entry_tokens`` span ``cdiv(window - 1, E) + 1`` entries."""
    return (window - 1 + entry_tokens - 1) // entry_tokens + 1


def fill_window_rows(
    block_tables: torch.Tensor,  # [bs, C] the requests' entry ids
    block_positions: torch.Tensor,  # [bs, T] each block row's position
    ctx_lens: torch.Tensor,  # [bs] keys each request's pool holds for the read
    scheduled_bs: int,
    window: int,
    entry_tokens: int,
    row_tables: torch.Tensor,  # [>= bs * T, NCOL] out, int32
    row_lens: torch.Tensor,  # [>= bs * T] out, int32
) -> None:
    """Write each block row's table and key count, request-major.

    A row's keys end at its own position, unless its request's ``ctx_lens``
    stops earlier: the allocation cap (`AllocationCap`) for a block that runs
    past the request's pages, or a pad row's length. Such a row reads the
    window ending at the cap, as the request-wide read reads the context up
    to it.

    Rows at or past ``scheduled_bs`` are padding: their output is discarded,
    and they read entry 0, which every pool has, rather than the table rows
    the target left there.
    """
    bs, T = block_positions.shape
    ncol = row_tables.shape[1]
    if ncol != window_table_cols(window, entry_tokens):
        raise ValueError(
            f"row tables are {ncol} entries wide, but a {window}-key window over "
            f"{entry_tokens}-token entries needs "
            f"{window_table_cols(window, entry_tokens)}"
        )
    ends = torch.minimum(block_positions + 1, ctx_lens.view(bs, 1).to(block_positions))
    first = torch.div(
        (ends - window).clamp_(min=0), entry_tokens, rounding_mode="floor"
    )
    cols = first.unsqueeze(-1) + torch.arange(ncol, device=first.device)
    # Columns past the table are past every row's keys; clamped only so the
    # gather stays in bounds.
    cols.clamp_(max=block_tables.shape[1] - 1)
    tables = row_tables[: bs * T].view(bs, T, ncol)
    tables.copy_(
        torch.gather(block_tables, 1, cols.view(bs, T * ncol)).view(bs, T, ncol)
    )
    tables[scheduled_bs:].zero_()
    row_lens[: bs * T].view(bs, T).copy_(ends - first * entry_tokens)
