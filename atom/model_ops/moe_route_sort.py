# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MoE routing and its sort in one launch (``ATOM_MOE_ROUTE_SORT_MIN_TOKENS``).

On a pass of at least that many rows, a layer whose routing aiter's
``kimik3_route_sort`` computes (sigmoid scores plus a bias, one expert group,
renormalised top-16 of 896 experts: Kimi-K3's) is routed by that launch instead
of ``biased_grouped_topk``. Its ids and weights are the same bits
``biased_grouped_topk`` writes, padding rows past the pass's real row count
included; the launch also writes the block_m-32 sort of those routes, which the
layer's ``fused_moe`` then takes (``register_presorted_moe``, ``layout="opus"``)
in place of its own ``moe_sorting``. aiter declines what it does not compute --
another shape, another arch, and the row counts where ``biased_grouped_topk``
answers with HERD's routes (``AITER_FLYDSL_USE_HERD``) -- and fused_moe ignores
(and logs once) a registration that does not fit its call, sorting itself. So the
switch changes which kernels run, never a route. 0 (the default) is off.
"""

import logging

import torch

from atom.utils import envs

logger = logging.getLogger("atom")

TOPK = 16
EXPERTS = 896

_SERVED_LOGGED: set = set()


def _routing_matches(layer, router_logits: torch.Tensor) -> bool:
    """The routing the launch computes, from the layer's own configuration
    (cheap, before any allocation)."""
    bias = layer.e_score_correction_bias
    return (
        layer.use_grouped_topk
        and layer.scoring_func == "sigmoid"
        and (layer.num_expert_group, layer.topk_group) == (1, 1)
        and layer.renormalize
        and layer.top_k == TOPK
        and layer.custom_routing_function is None
        and layer.num_fused_shared_experts == 0
        and bias is not None
        and bias.dtype == torch.float32
        and router_logits.ndim == 2
        and router_logits.shape[1] == EXPERTS
    )


def route_and_sort(layer, x: torch.Tensor, router_logits: torch.Tensor, num_valid_rows):
    """``(topk_weights, topk_ids, presort)`` of the launch, or None when the
    switch is off, the pass is narrower than it, or the layer or aiter declines.

    ``num_valid_rows`` is the pass's real row count on the device (or None), the
    count ``biased_grouped_topk`` and the layer's ``fused_moe`` are given.
    ``presort`` is the registration for that ``fused_moe`` call.
    """
    min_rows = envs.ATOM_MOE_ROUTE_SORT_MIN_TOKENS
    rows = router_logits.shape[0]
    if min_rows <= 0 or rows < min_rows or not _routing_matches(layer, router_logits):
        return None
    try:
        from aiter.ops.flydsl.moe_route_sort import (
            alloc_route_sort_outputs,
            kimik3_route_sort,
            route_sort_presort,
            route_sort_serves,
        )
    except ImportError:
        return None
    logits = router_logits.contiguous()
    # fused_moe accumulates into a [rows, x width] buffer of x's dtype; the
    # launch zeroes one of that shape when it can (bf16), else none.
    cols = x.shape[-1] if x.dtype == torch.bfloat16 and x.ndim == 2 else 0
    out = alloc_route_sort_outputs(rows, logits.device, moe_buf_cols=cols)
    bias = layer.e_score_correction_bias
    if not route_sort_serves(logits, bias, out["topk_weights"], out["topk_ids"]):
        return None
    kimik3_route_sort(
        logits,
        bias,
        out,
        routed_scaling_factor=float(layer.routed_scaling_factor),
        num_valid_rows=num_valid_rows,
    )
    if rows not in _SERVED_LOGGED:
        _SERVED_LOGGED.add(rows)
        logger.info(
            "ATOM_MOE_ROUTE_SORT_MIN_TOKENS: one-launch route + sort on a "
            "%d-row pass (logged once per row count)",
            rows,
        )
    return out["topk_weights"], out["topk_ids"], route_sort_presort(out, num_valid_rows)


def register_for(presort, topk_ids: torch.Tensor) -> None:
    """Hand the next ``fused_moe`` the launch's sort when it is about to take
    the very ids the launch wrote (``place_experts`` returned them as they
    were); aiter checks the rest of the call and ignores a mismatch."""
    if presort is None or presort["topk_ids_ptr"] != topk_ids.data_ptr():
        return
    from aiter.fused_moe import register_presorted_moe

    register_presorted_moe(presort)
