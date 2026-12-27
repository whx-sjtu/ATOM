# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Opt-in prefill indexer kernels loaded by path (A/B; both unset = no change).

ATOM_K31_MQA_DIR: a dir whose mqa_logits_hk.py `fp8_mqa_logits` (aiter's
signature) scores the packed prefill bands in place of aiter's, e.g. the
balanced-split K3.1 kernel (bit-identical logits).
ATOM_K31_IDX_FUSED: a dir whose idx_fused.py scores and top-k's the packed
prefill bands it `wants` (long rows, stable=False) without the fp32 logits
plane (`sample_keys`, `band_topk`, and `finish` for the rows it could not vouch
for). The dirs' other files stay off sys.path.
"""

import importlib.util
import os


def _by_path(d, name):
    if not d:
        return None
    spec = importlib.util.spec_from_file_location(name, os.path.join(d, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m = _by_path(os.environ.get("ATOM_K31_MQA_DIR", ""), "mqa_logits_hk")
mqa = None if _m is None else _m.fp8_mqa_logits
idx = _by_path(os.environ.get("ATOM_K31_IDX_FUSED", ""), "idx_fused")
