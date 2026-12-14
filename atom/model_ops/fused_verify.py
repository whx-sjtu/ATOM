# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The verify of a temperature-only speculative step in two launches
(``ATOM_SPEC_FUSED_VERIFY``), in place of ~15: the two logits gathers, the
verification and bonus draws (noise, tile, pick each), their concatenation,
rank 0's broadcast of them, the target argmax, the synthetic uniforms, the
rejection kernel and the next-id gather.

1. ``_pick_tile_kernel`` (request, row, vocab tile): each row's best key on
   its tile. A row is its target logits row or, after its drafts, its bonus
   row. The key is the logit (the argmax, lowest id on a tie), or for a
   sampled row (temperature above ``SAMPLER_EPS``; the bonus, and under exact
   match every row) logit / T plus Gumbel noise: the Gumbel-max draw, the
   distribution of the sampler's exponential race.
2. ``_verify_kernel`` (request): each row's pick from its tiles, then the
   accept walk -- exact match against the target's pick, or the synthetic
   per-position rates on in-kernel uniforms -- the bonus, the -1 tail, the
   verdict (`verify_kernels._finish_request`'s layout) and the next step's
   input id (the last token emitted).

The noise and uniforms come from Philox keyed by a per-step seed, the row and
the token id, so every TP rank, holding the same logits bit for bit, draws the
same ids: no broadcast. Ported from vLLM's v1 GPU runner (vllm-project/vllm
@ 020490af, Apache-2.0, Copyright contributors to the vLLM project): the
tiled Gumbel-max pick and its noise of ``vllm/v1/worker/gpu/sample/gumbel.py``
(``gumbel_noised_argmax``, ``_gumbel_sample_kernel``, ``_log1p_neg_stable``)
and the per-request walk of ``spec_decode/rejection_sampler_utils.py``."""

import torch
import triton
import triton.language as tl

from atom.model_ops.verify_kernels import _draft_token

# Vocab tile a program reduces.
_BLOCK_V = 4096
# The smallest positive fp32 `tl.rand` gives (vLLM's `_TL_RAND_MIN`).
_RAND_MIN = tl.constexpr(4.6566127342e-10)
# Steps apart the per-step seeds; the walk's uniforms take seed + 1.
_SEED_BASE = 0x2545F491


@triton.jit
def _log1p_neg_stable(value):
    # log(1 - value), exact enough at value -> 0, where the winning Gumbel tail
    # is drawn (vLLM gumbel.py).
    polynomial = 1.0 / 8.0
    polynomial = 1.0 / 7.0 + value * polynomial
    polynomial = 1.0 / 6.0 + value * polynomial
    polynomial = 1.0 / 5.0 + value * polynomial
    polynomial = 1.0 / 4.0 + value * polynomial
    polynomial = 1.0 / 3.0 + value * polynomial
    polynomial = 1.0 / 2.0 + value * polynomial
    polynomial = 1.0 + value * polynomial
    series = -value * polynomial
    direct = tl.log(tl.maximum(1.0 - value, 5.960464477539063e-08))
    return tl.where(value < 0.25, series, direct)


@triton.jit
def _request_span(cu_num_draft_tokens_ptr, req):
    if req == 0:
        start = 0
    else:
        start = tl.load(cu_num_draft_tokens_ptr + req - 1)
    return start, tl.load(cu_num_draft_tokens_ptr + req) - start


@triton.jit(do_not_specialize=["seed"])
def _pick_tile_kernel(
    part_key_ptr,  # [batch_size, num_spec_steps + 1, n_tiles] fp32
    part_idx_ptr,  # same, int32
    logits_ptr,
    logits_stride,
    cu_num_draft_tokens_ptr,  # [batch_size]
    target_logits_indices_ptr,  # [num_tokens]
    bonus_logits_indices_ptr,  # [batch_size]
    temperatures_ptr,  # [batch_size] fp32
    seed,
    vocab_size,
    greedy_eps,
    SAMPLE_TARGETS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    req = tl.program_id(0)
    j = tl.program_id(1)
    tile = tl.program_id(2)
    start, num_draft = _request_span(cu_num_draft_tokens_ptr, req)
    if j > num_draft:
        return
    if j == num_draft:
        row = tl.load(bonus_logits_indices_ptr + req).to(tl.int64)
    else:
        row = tl.load(target_logits_indices_ptr + start + j).to(tl.int64)
    cols = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = cols < vocab_size
    key = tl.load(
        logits_ptr + row * logits_stride + cols,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)
    temp = tl.load(temperatures_ptr + req)
    sampled = temp > greedy_eps
    if not SAMPLE_TARGETS:
        sampled = sampled & (j == num_draft)
    if sampled:
        flat_row = req * tl.num_programs(1) + j
        u = tl.maximum(tl.rand(seed, flat_row * vocab_size + cols), _RAND_MIN)
        gumbel = -tl.log(-_log1p_neg_stable(u))
        key = tl.where(mask, key / tl.maximum(temp, 1e-5) + gumbel, float("-inf"))
    best, at = tl.max(
        key, axis=0, return_indices=True, return_indices_tie_break_left=True
    )
    out = (req * tl.num_programs(1) + j) * tl.num_programs(2) + tile
    tl.store(part_key_ptr + out, best)
    tl.store(part_idx_ptr + out, tile * BLOCK_V + at)


@triton.jit
def _row_pick(part_key_ptr, part_idx_ptr, base, tiles, n_tiles):
    keys = tl.load(
        part_key_ptr + base + tiles, mask=tiles < n_tiles, other=float("-inf")
    )
    # The lowest tile among equal keys: the lowest id.
    _, at = tl.max(
        keys, axis=0, return_indices=True, return_indices_tie_break_left=True
    )
    return tl.load(part_idx_ptr + base + at)


@triton.jit(do_not_specialize=["seed", "num_spec_steps"])
def _verify_kernel(
    output_token_ids_ptr,  # [batch_size, num_spec_steps + 1]
    verdict_ptr,  # [3, batch_size]: accepted drafts, rejected, anchor row
    next_ids_ptr,  # [batch_size]: the last token emitted
    part_key_ptr,
    part_idx_ptr,
    n_tiles,
    cu_num_draft_tokens_ptr,
    input_ids_ptr,
    target_logits_indices_ptr,
    bonus_logits_indices_ptr,
    cond_rates_ptr,  # [num_spec_steps]: P(accept pos | accepted through pos-1)
    seed,
    num_spec_steps,
    SYNTHETIC: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    req = tl.program_id(0)
    start, num_draft = _request_span(cu_num_draft_tokens_ptr, req)
    tiles = tl.arange(0, BLOCK_T)
    row_base = req * (num_spec_steps + 1) * n_tiles
    out_row = output_token_ids_ptr + req * (num_spec_steps + 1)

    rejected = False
    last_checked = -1
    next_id = tl.full((), -1, tl.int32)
    for pos in range(num_draft):
        if rejected:
            output_id = tl.full((), -1, tl.int32)
        else:
            pick = _row_pick(
                part_key_ptr, part_idx_ptr, row_base + pos * n_tiles, tiles, n_tiles
            )
            draft = _draft_token(
                input_ids_ptr, target_logits_indices_ptr, start + pos
            ).to(tl.int32)
            if SYNTHETIC:
                u = tl.rand(seed + 1, start + pos)
                accept = u < tl.load(cond_rates_ptr + pos)
            else:
                accept = draft == pick
            if accept:
                output_id = draft
            else:
                output_id = pick
                rejected = True
            last_checked += 1
            next_id = output_id
        tl.store(out_row + pos, output_id)

    # `verify_kernels._finish_request`, with the bonus picked here.
    num_accepted = last_checked
    if rejected:
        bonus = tl.full((), -1, tl.int32)
    else:
        bonus = _row_pick(
            part_key_ptr, part_idx_ptr, row_base + num_draft * n_tiles, tiles, n_tiles
        )
        num_accepted += 1
        next_id = bonus
    tl.store(out_row + num_draft, bonus)
    for pos in range(num_draft + 1, num_spec_steps + 1):
        tl.store(out_row + pos, -1)
    batch_size = tl.num_programs(0)
    anchor = tl.load(bonus_logits_indices_ptr + req) - num_draft
    tl.store(verdict_ptr + req, num_accepted)
    tl.store(verdict_ptr + batch_size + req, num_spec_steps - num_accepted)
    tl.store(verdict_ptr + 2 * batch_size + req, anchor + num_accepted)
    tl.store(next_ids_ptr + req, next_id)


class FusedVerify:
    """The two launches and their per-step seed. Every TP rank must call it
    on the same steps (its gate reads only the batch), which keeps the seeds,
    and so the draws, equal across ranks."""

    def __init__(self):
        self.step = 0

    def __call__(
        self,
        logits: torch.Tensor,  # [rows, V], the step's logits, equal on every rank
        input_ids: torch.Tensor,
        cu_num_draft_tokens: torch.Tensor,
        target_logits_indices: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        num_spec_steps: int,
        temperatures: torch.Tensor,  # [batch_size] fp32, clamped to greedy_eps
        greedy_eps: float,
        cond_rates: torch.Tensor | None,  # synthetic acceptance, else exact match
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(output ids [bs, k + 1], verdict [3, bs], next input ids [bs])."""
        bs = cu_num_draft_tokens.shape[0]
        vocab = logits.shape[1]
        k1 = num_spec_steps + 1
        n_tiles = triton.cdiv(vocab, _BLOCK_V)
        # tl.rand's offsets are int32.
        assert bs * k1 * vocab < 2**31 and logits.stride(1) == 1
        assert temperatures.dtype == torch.float32 and temperatures.shape == (bs,)
        dev = logits.device
        part_key = torch.empty((bs, k1, n_tiles), dtype=torch.float32, device=dev)
        part_idx = torch.empty((bs, k1, n_tiles), dtype=torch.int32, device=dev)
        out = torch.empty((bs, k1), dtype=torch.int32, device=dev)
        verdict = torch.empty((3, bs), dtype=torch.int32, device=dev)
        next_ids = torch.empty(bs, dtype=torch.int32, device=dev)
        seed = (_SEED_BASE + 2 * self.step) & 0x3FFFFFFF
        self.step += 1
        synthetic = cond_rates is not None
        _pick_tile_kernel[(bs, k1, n_tiles)](
            part_key,
            part_idx,
            logits,
            logits.stride(0),
            cu_num_draft_tokens,
            target_logits_indices,
            bonus_logits_indices,
            temperatures,
            seed,
            vocab,
            greedy_eps,
            SAMPLE_TARGETS=not synthetic,
            BLOCK_V=_BLOCK_V,
            num_warps=4,
        )
        _verify_kernel[(bs,)](
            out,
            verdict,
            next_ids,
            part_key,
            part_idx,
            n_tiles,
            cu_num_draft_tokens,
            input_ids,
            target_logits_indices,
            bonus_logits_indices,
            cond_rates if synthetic else temperatures,
            seed,
            num_spec_steps,
            SYNTHETIC=synthetic,
            BLOCK_T=max(16, triton.next_power_of_2(n_tiles)),
            num_warps=1,
        )
        return out, verdict, next_ids
