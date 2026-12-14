# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM_MONO_DSA_FRONT's binding: which DSA layers the D1a front takes. The
launch itself (numerics, timing) is checked on a GPU."""

from types import SimpleNamespace

import pytest
import torch

from atom.models.kimi_k3.mono.config import DSA_FRONT_SPLIT, DSA_G_ROWS, HIDDEN
from atom.models.kimi_k3.mono.weights import bind_dsa_front
from atom.mono.runtime.consensus import MonoUnsupported

BF16 = torch.bfloat16


def _norm(n, eps=1e-6):
    return SimpleNamespace(weight=torch.ones(n, dtype=BF16), eps=eps)


def _layer(layer_id=3, **over):
    split = sum(DSA_FRONT_SPLIT)
    merge = SimpleNamespace(
        ready=True,
        weight=torch.zeros(split + DSA_G_ROWS, HIDDEN, dtype=BF16),
        split=split,
    )
    attn = SimpleNamespace(
        _qkvg_merge=merge,
        projection_split_sizes=list(DSA_FRONT_SPLIT),
        qknorm_dtype=BF16,
        fuse_input_norm_quant=False,
        q_a_layernorm=_norm(DSA_FRONT_SPLIT[0]),
        kv_a_layernorm=_norm(DSA_FRONT_SPLIT[1]),
    )
    site = SimpleNamespace(
        num_blocks=-(-layer_id // 12),
        out_quant_dtype=None,
        norm=_norm(HIDDEN),
        proj=SimpleNamespace(weight=torch.ones(1, HIDDEN, dtype=BF16)),
        out_norm=_norm(HIDDEN),
    )
    for key, value in over.items():
        target, name = key.split(".")
        setattr({"attn": attn, "site": site, "merge": merge}[target], name, value)
    return SimpleNamespace(self_attn=attn, self_attention_attn_res=site)


def test_binds_a_production_dsa_front():
    front = bind_dsa_front(_layer(15), 15)
    assert front.blocks == 2 and front.split == sum(DSA_FRONT_SPLIT)
    assert front.w.shape == (sum(DSA_FRONT_SPLIT) + DSA_G_ROWS, HIDDEN)


@pytest.mark.parametrize(
    "over",
    [
        {"merge.ready": False},  # ATOM_FUSB_QKVG off: no merged weight
        {"attn.qknorm_dtype": torch.float8_e4m3fn},  # the norms quantize q
        {"attn.fuse_input_norm_quant": True},
        {"attn.projection_split_sizes": [1536, 512, 64]},  # no indexer rows
        {"site.num_blocks": 8},  # the seam mixes another bank prefix
        {"site.out_quant_dtype": torch.float8_e4m3fn},
    ],
)
def test_refuses_what_it_does_not_reproduce(over):
    with pytest.raises(MonoUnsupported):
        bind_dsa_front(_layer(3, **over), 3)


def test_refuses_a_block_closing_layer():
    with pytest.raises(MonoUnsupported):
        bind_dsa_front(_layer(12), 12)
