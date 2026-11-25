# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit tests for the released Kimi-K3.1 DSpark draft
(``Inferact/Kimi-K3.1-Pro-DSpark`` @ e4e6e626, a speculators checkpoint).

Config flattening and the per-row window arithmetic run on CPU; the read
against the speculators mask and the model hooks need the aiter/triton stack
and a GPU.

The mask the draft was trained with (speculators
``create_anchor_block_mask_mod``, causal, ``sliding_window = W``): block row
``i`` of the block anchored at ``q_anchor`` sits at ``P = q_anchor + i`` and
sees context keys ``P - W < k < q_anchor`` and block rows ``j <= i``. ATOM's
context is ``[0, anchor]`` and its block rows ``anchor + 1 + i``, so
``q_anchor = anchor + 1``.
"""

import copy
import json

import pytest
from conftest import gpu_stack_import

# The checkpoint's config.json at e4e6e626, less `auto_map` and
# `speculators_config`, which nothing reads.
RELEASED = {
    "architectures": ["DSparkDraftModel"],
    "aux_hidden_state_layer_ids": [76, 80, 84, 88, 92],
    "block_size": 7,
    "confidence_head_with_markov": True,
    "draft_vocab_size": 163840,
    "dtype": "bfloat16",
    "enable_confidence_head": True,
    "full_attention_causal": True,
    "markov_head_type": "vanilla",
    "markov_rank": 512,
    "mask_token_id": 163839,
    "sample_from_anchor": True,
    "sliding_window_non_causal": False,
    "speculators_model_type": "dspark",
    "speculators_version": "0.9.0a331",
    "target_hidden_size": None,
    "tie_word_embeddings": False,
    "transformer_layer_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 163584,
        "eos_token_id": 163586,
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": 7168,
        "initializer_range": 0.02,
        "intermediate_size": 14336,
        "layer_types": ["sliding_attention"] * 5,
        "max_position_embeddings": 1048576,
        "max_window_layers": 28,
        "model_type": "qwen3",
        "num_attention_heads": 96,
        "num_hidden_layers": 5,
        "num_key_value_heads": 16,
        "pad_token_id": 163839,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": 2048,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": True,
        "vocab_size": 163840,
    },
}


def _released(**overrides):
    cfg = copy.deepcopy(RELEASED)
    layer = overrides.pop("layer", {})
    cfg.update(overrides)
    cfg["transformer_layer_config"].update(layer)
    return cfg


def _flat(**overrides):
    from atom.config import flatten_speculators_dspark_config

    return flatten_speculators_dspark_config(_released(**overrides))


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


def test_released_config_flattens_to_the_swa_draft():
    """The nested layer geometry comes up to the top, the DSpark fields stay,
    and the aux ids, which count the embedding as hidden state 0, become the
    target layers 75..91 -- the same taps as the preview's."""
    hf = _flat()
    assert hf.architectures == ["K3DSparkGQASWAModel"]
    assert hf.target_layer_ids == [75, 79, 83, 87, 91]
    assert (hf.num_attention_heads, hf.num_key_value_heads, hf.head_dim) == (96, 16, 64)
    assert (hf.hidden_size, hf.intermediate_size, hf.num_hidden_layers) == (
        7168,
        14336,
        5,
    )
    assert hf.sliding_window == 2048
    assert hf.rope_parameters == {"rope_theta": 10000.0, "rope_type": "default"}
    assert hf.max_position_embeddings == 1048576
    assert (hf.mask_token_id, hf.markov_rank, hf.markov_head_type) == (
        163839,
        512,
        "vanilla",
    )
    assert hf.sample_from_anchor is True
    assert getattr(hf, "kv_lora_rank", None) is None


def test_flattened_config_normalizes_like_the_other_standalone_drafts():
    from atom.config import SpeculativeConfig

    hf = _flat()
    SpeculativeConfig.hf_config_override(hf, model_path=None)
    assert hf.architectures == ["K3DSparkGQASWAModel"]
    assert hf.dspark_target_layer_ids == [75, 79, 83, 87, 91]
    assert hf.dspark_noise_token_id == 163839
    assert hf.dspark_markov_rank == 512
    assert hf.dspark_with_draft is True
    # As for the other standalone drafts, --num-speculative-tokens sizes the block.
    assert getattr(hf, "dspark_block_size", None) is None
    SpeculativeConfig.hf_config_override(hf, model_path=None)
    assert hf.architectures == ["K3DSparkGQASWAModel"]


def test_get_hf_config_flattens_a_speculators_checkpoint_dir(tmp_path):
    """Read off disk without AutoConfig, whose `auto_map` class would import
    the `speculators` package."""
    from atom.config import get_hf_config

    cfg = _released(auto_map={"": "config.DSparkSpeculatorConfig"})
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    hf = get_hf_config(str(tmp_path), trust_remote_code=True)
    assert hf.architectures == ["K3DSparkGQASWAModel"]
    assert hf.target_layer_ids == [75, 79, 83, 87, 91]


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"sliding_window_non_causal": True}, "non-causal"),
        ({"layer": {"is_causal": False}}, "non-causal"),
        (
            {"layer": {"layer_types": ["sliding_attention"] * 4 + ["full_attention"]}},
            "every layer sliding",
        ),
        ({"layer": {"sliding_window": None}}, "sliding_window"),
        ({"sample_from_anchor": False}, "bonus-token anchor"),
        ({"markov_head_type": "gated"}, "markov_head_type"),
    ],
)
def test_a_speculators_draft_atom_does_not_run_is_refused(overrides, match):
    with pytest.raises(ValueError, match=match):
        _flat(**overrides)


def test_explicit_causality_overrides_the_sliding_default():
    """`transformer_layer_config.is_causal` wins over
    `sliding_window_non_causal`, as in speculators."""
    hf = _flat(sliding_window_non_causal=True, layer={"is_causal": True})
    assert hf.architectures == ["K3DSparkGQASWAModel"]


def test_the_swa_draft_resolves_to_mha():
    """No latent rank: an MHA draft with a pool of its own, as the RadixArk
    draft, though its model_type is the `qwen3` a target could carry."""
    selector = gpu_stack_import("atom.utils.selector")
    assert selector.attn_family(_flat()) is selector.Family.MHA


# --------------------------------------------------------------------------
# Per-row windows (pure torch)
# --------------------------------------------------------------------------


def _rows_mod():
    pytest.importorskip("torch")
    from atom.model_ops.attentions import dspark_window_rows

    return dspark_window_rows


@pytest.mark.parametrize(
    "window,entry,cols", [(2048, 512, 5), (2048, 1024, 3), (2048, 64, 33), (4, 4, 2)]
)
def test_window_table_cols(window, entry, cols):
    assert _rows_mod().window_table_cols(window, entry) == cols


def _slot(block_tables, b, pos, E):
    return int(block_tables[b, pos // E]) * E + pos % E


def _kernel_slots(row_tables, row_lens, r, W, E):
    """The slots aiter's window mask lets one-query sequence ``r`` read:
    keys ``[max(0, n - W), n)`` of its table, ``n = row_lens[r]``."""
    n = int(row_lens[r])
    return {int(row_tables[r, k // E]) * E + k % E for k in range(max(0, n - W), n)}


@pytest.mark.parametrize("E,W", [(4, 6), (8, 8), (5, 13)])
def test_each_row_reads_exactly_its_speculators_window(E, W):
    """Over random anchors, a row's compact table and length cover exactly the
    slots of keys ``(P - W, P]``: the context's within the window and the
    block's up to the row."""
    torch = pytest.importorskip("torch")
    rows = _rows_mod()
    gen = torch.Generator().manual_seed(0)
    bs, T, C = 5, 4, 12
    ncol = rows.window_table_cols(W, E)
    # Distinct shuffled entries, so a wrong column reads another entry.
    block_tables = torch.randperm(bs * C, generator=gen).view(bs, C).to(torch.int32)
    anchors = torch.tensor([0, 1, W - 2, W + 3, C * E - T - 1])
    positions = anchors.view(bs, 1) + 1 + torch.arange(T).view(1, T)
    ctx_lens = (anchors + 1 + T).to(torch.int32)
    row_tables = torch.full((bs * T, ncol), -7, dtype=torch.int32)
    row_lens = torch.zeros(bs * T, dtype=torch.int32)
    rows.fill_window_rows(
        block_tables, positions, ctx_lens, bs, W, E, row_tables, row_lens
    )
    for b in range(bs):
        q_anchor = int(anchors[b]) + 1
        for i in range(T):
            P = q_anchor + i
            ctx = [k for k in range(q_anchor) if k > P - W]
            blk = [q_anchor + j for j in range(i + 1)]
            want = {_slot(block_tables, b, p, E) for p in ctx + blk}
            got = _kernel_slots(row_tables, row_lens, b * T + i, W, E)
            assert got == want, (b, i)
            # The kernel never walks more than the window plus one entry.
            assert int(row_lens[b * T + i]) <= W + E - 1


def test_a_capped_row_reads_the_window_ending_at_the_cap_and_pad_rows_read_entry_0():
    """A block past its request's allocation is capped (`AllocationCap`): its
    rows read the window ending at the cap, as the request-wide read reads
    up to it. Pad rows read entry 0 within one entry."""
    torch = pytest.importorskip("torch")
    rows = _rows_mod()
    E, W, T = 4, 6, 3
    block_tables = torch.tensor(
        [[3, 9, 2, 0], [7, 5, 1, 6], [11, 12, 13, 14]], dtype=torch.int32
    )
    # Request 0: anchor 6, block rows at 7, 8, 9, allocation 8 keys (2 entries).
    positions = torch.tensor([[7, 8, 9], [3, 4, 5], [1, 2, 3]])
    ctx_lens = torch.tensor([8, 6, 1 + T], dtype=torch.int32)
    ncol = rows.window_table_cols(W, E)
    row_tables = torch.empty(4 * T, ncol, dtype=torch.int32)
    row_lens = torch.empty(4 * T, dtype=torch.int32)
    rows.fill_window_rows(
        block_tables, positions, ctx_lens, 2, W, E, row_tables, row_lens
    )
    # Row 0 (P = 7) is inside the cap: keys (1, 7]. Rows 1 and 2 (P = 8, 9)
    # pass the cap of 8 keys and read the window ending there, the same [2, 8).
    capped = {_slot(block_tables, 0, p, E) for p in range(2, 8)}
    for r in range(T):
        assert _kernel_slots(row_tables, row_lens, r, W, E) == capped
    # Request 1 (P = 3, 4, 5) is shorter than the window: keys from 0.
    for i in range(T):
        assert _kernel_slots(row_tables, row_lens, T + i, W, E) == {
            _slot(block_tables, 1, p, E) for p in range(4 + i)
        }
    # Pad rows: entry 0 only, and no key past their pad length.
    assert row_tables[2 * T : 3 * T].eq(0).all()
    assert row_lens[2 * T : 3 * T].le(E).all()


def test_row_tables_of_the_wrong_width_are_refused():
    torch = pytest.importorskip("torch")
    rows = _rows_mod()
    with pytest.raises(ValueError, match="entries wide"):
        rows.fill_window_rows(
            torch.zeros(1, 4, dtype=torch.int32),
            torch.tensor([[1, 2]]),
            torch.tensor([3], dtype=torch.int32),
            1,
            2048,
            512,
            torch.empty(2, 4, dtype=torch.int32),
            torch.empty(2, dtype=torch.int32),
        )


# --------------------------------------------------------------------------
# The read against the speculators mask (GPU)
# --------------------------------------------------------------------------


def _reference(
    q,
    k_pool,
    v_pool,
    block_tables,
    anchors,
    T,
    W,
    scale,
    hkv,
    *,
    window=True,
    causal=True,
):
    """fp32 attention of each block row over the keys the speculators mask
    gives it, gathered slot by slot; ``window`` / ``causal`` off drop that
    half of the mask, for the read to be told apart from."""
    import torch

    rows, hq, d = q.shape
    g, E = hq // hkv, k_pool.shape[1]
    out = torch.empty(rows, hq, d, dtype=torch.float32, device=q.device)
    for b, anchor in enumerate(anchors):
        q_anchor = anchor + 1
        n = q_anchor + T
        pos = torch.arange(n, device=q.device)
        ent = block_tables[b, pos // E].long()
        k = k_pool[ent, pos % E].float()
        v = v_pool[ent, pos % E].float()
        for i in range(T):
            P = q_anchor + i
            vis = pos < q_anchor
            if window:
                vis &= pos > P - W
            vis |= (pos >= q_anchor) & ((pos <= P) if causal else True)
            r = b * T + i
            qr = q[r].float().view(hkv, g, d)
            s = torch.einsum("hgd,nhd->hgn", qr, k) * scale
            s = s.masked_fill(~vis.view(1, 1, n), float("-inf"))
            p = torch.softmax(s, dim=-1)
            out[r] = torch.einsum("hgn,nhd->hgd", p, v).reshape(hq, d)
    return out


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
@pytest.mark.parametrize("T", [4, 7])
def test_window_read_matches_the_speculators_mask(kv_dtype, T):
    """The per-row `unified_attention` read IS the trained mask.

    Draft shape at TP8: 12 q / 2 kv heads, head_dim 64, an entry of
    `block_size 64 * dcp 8 = 512` tokens, W = 2048. Anchors before, at and
    far past the window, one mid-entry; a pad row.

    The data makes both halves of the mask matter: q and keys share one lane,
    pushed apart for most keys and together for the block rows and for the
    keys around every row's window start. A read that drops the window, or
    shares one window per request, or drops the causal mask inside the block,
    lands far from the reference.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    pytest.importorskip("aiter")
    dba = gpu_stack_import("atom.model_ops.attentions.dspark_block_attn")

    torch.manual_seed(0)
    dev = torch.device("cuda")
    hkv, g, d, E, W = 2, 6, 64, 512, 2048
    hq = hkv * g
    anchors = [5, W - 3, 3 * E + 17, 9000]
    bs = len(anchors)
    C = (max(anchors) + 1 + T) // E + 2
    n_entries = (bs + 1) * C
    perm = torch.randperm(n_entries - 1)[: (bs + 1) * C - 1] + 1
    block_tables = torch.zeros(bs + 1, C, dtype=torch.int32)
    block_tables.view(-1)[1:] = perm.to(torch.int32)
    block_tables = block_tables.to(dev)

    k_pool = torch.randn(n_entries, E, hkv, d, device=dev, dtype=torch.bfloat16)
    v_pool = torch.randn_like(k_pool)
    q = torch.randn((bs + 1) * T, hq, d, device=dev, dtype=torch.bfloat16)
    q[..., 0] += 4
    k_pool[..., 0] -= 4
    for b, anchor in enumerate(anchors):
        q_anchor = anchor + 1
        hot = list(range(q_anchor, q_anchor + T))
        hot += [p for p in range(q_anchor - W - 2, q_anchor + T - W + 2) if p >= 0]
        pos = torch.tensor(hot, device=dev)
        k_pool[block_tables[b, pos // E].long(), pos % E, :, 0] += 8
    if kv_dtype == "fp8":
        from aiter import dtypes

        k_pool, v_pool = k_pool.to(dtypes.fp8), v_pool.to(dtypes.fp8)
    scale = d**-0.5

    read = dba.DSparkGQAWindowBlockAttention(
        dev,
        max_bs=8,
        num_heads=hq,
        num_kv_heads=hkv,
        block_rows=T,
        head_size=d,
        block_size=E,
        kv_dtype=k_pool.dtype,
        softmax_scale=scale,
        window=W,
    )
    anchors_t = torch.tensor(anchors + [0], device=dev)
    positions = anchors_t.view(-1, 1) + 1 + torch.arange(T, device=dev).view(1, T)
    ctx_lens = (anchors_t + 1 + T).to(torch.int32)
    ctx_lens[bs] = 1 + T
    read.prepare(block_tables, positions, ctx_lens, bs)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    q_ref = q.to(k_pool.dtype).to(q.dtype) if read.casts_q else q.clone()
    o = read(q, k_pool, v_pool, one, one)[: bs * T].float()
    assert torch.isfinite(o).all()

    args = (q_ref[: bs * T], k_pool, v_pool, block_tables, anchors, T, W, scale, hkv)
    ref = _reference(*args)
    tol = 6e-2 if kv_dtype == "fp8" else 2.5e-2
    torch.testing.assert_close(o, ref, atol=tol, rtol=5e-2)
    err = (o - ref).abs().max().item()
    for wrong in ({"window": False}, {"causal": False}):
        far = (o - _reference(*args, **wrong)).abs().max().item()
        assert far > 10 * err, (wrong, err, far)


def test_window_read_asks_the_gluon_gate_with_its_own_arguments(monkeypatch):
    """The fp8 q cast follows aiter's gate asked with the read as launched:
    the unfolded heads, the window, and the window's key bound."""
    torch = pytest.importorskip("torch")
    dba = gpu_stack_import("atom.model_ops.attentions.dspark_block_attn")
    seen = []
    monkeypatch.setattr(
        dba.ua, "_gfx950_gluon_supported", lambda p: seen.append(p) or True
    )
    monkeypatch.setattr(dba, "get_num_sms", lambda: 256)
    read = dba.DSparkGQAWindowBlockAttention(
        "cpu",
        max_bs=2,
        num_heads=12,
        num_kv_heads=2,
        block_rows=4,
        head_size=64,
        block_size=512,
        kv_dtype=torch.float8_e4m3fn,
        softmax_scale=0.125,
        window=2048,
    )
    assert read.casts_q
    (p,) = seen
    assert (p.num_query_heads, p.num_kv_heads, p.num_queries_per_kv) == (12, 2, 6)
    assert p.sliding_window == 2048 and p.causal and p.all_decode
    assert p.max_seqlen_k == read.max_seqlen_k == 5 * 512
    assert read._row_tables.shape == (8, 5) and read._cu_seqlens_q.shape == (9,)


# --------------------------------------------------------------------------
# Model hooks (GPU stack)
# --------------------------------------------------------------------------


def test_swa_draft_taps_the_running_prefix_and_loads_the_released_names():
    """No aggregate tap: the proposer falls back to the running prefix. The
    checkpoint's names load as the RadixArk draft's do."""
    from atom.model_loader.weight_names import CheckpointNameRewriter

    m = gpu_stack_import("atom.models.kimi_k3_dspark_gqa")
    cls = m.KimiK3DSparkGQASWA
    assert cls.target_aux_capture_spec is None
    assert m.KimiK3DSparkGQA.target_aux_capture_spec is not None
    assert cls.decoder_layer_cls.attention_cls is m.KimiK3DSparkGQASWAAttention
    drafter = gpu_stack_import("atom.spec_decode.drafter")
    registry = next(
        v
        for v in vars(drafter).values()
        if isinstance(v, dict) and "K3DSparkGQAModel" in v
    )
    assert registry["K3DSparkGQASWAModel"].endswith("KimiK3DSparkGQASWA")
    rewriter = CheckpointNameRewriter(
        weights_mapper=cls.weights_mapper,
        skip_weight_prefixes=cls.skip_weight_prefixes,
        spec_decode=True,
        num_hidden_layers=5,
    )
    assert rewriter.rewrite("norm.weight") == "final_norm.weight"
    for name in ("fc.weight", "hidden_norm.weight", "markov_head.markov_w2.weight"):
        assert rewriter.rewrite(name) == name
    assert rewriter.rewrite("confidence_head.proj.bias") is None


def test_swa_prepare_paged_block_caps_then_cuts_each_rows_window():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU: pinned staging and a CUDA event")
    m = gpu_stack_import("atom.models.kimi_k3_dspark_gqa")
    dba = gpu_stack_import("atom.model_ops.attentions.dspark_block_attn")
    draft = m.KimiK3DSparkGQASWA.__new__(m.KimiK3DSparkGQASWA)
    E, T, W = 8, 3, 8
    draft._alloc_cap = gpu_stack_import("atom.models.dspark_draft").AllocationCap(
        4, "cuda"
    )
    draft._block_attn = dba.DSparkGQAWindowBlockAttention(
        "cuda",
        max_bs=4,
        num_heads=2,
        num_kv_heads=1,
        block_rows=T,
        head_size=64,
        block_size=E,
        kv_dtype=torch.bfloat16,
        softmax_scale=0.125,
        window=W,
    )
    block_tables = torch.tensor(
        [[4, 9, 0], [6, 2, 0], [0, 0, 0]], dtype=torch.int32, device="cuda"
    )
    # Request 0 holds one entry and its block crosses into a second.
    pos = torch.tensor([[E - 2, E - 1, E], [10, 11, 12], [1, 2, 3]], device="cuda")
    slots = torch.zeros(3, T, dtype=torch.int64, device="cuda")
    ctx = torch.tensor([E + 1, 13, 1 + T], dtype=torch.int32, device="cuda")
    draft.prepare_paged_block(None, block_tables, pos, slots, ctx, [1, 2], 2, E)
    assert ctx.tolist() == [E, 13, 1 + T]
    lens = draft._block_attn._row_lens[: 3 * T].view(3, T).tolist()
    tables = draft._block_attn._row_tables[: 3 * T].view(3, T, -1)
    # Request 0: rows end at 7, 8, then the cap of 8.
    assert lens[0] == [E - 1, E, E]
    assert tables[0, :, 0].tolist() == [4, 4, 4]
    # Request 1: rows at 10..12 end past the window's first entry boundary
    # (13 - 8 = 5 < 8), so they start at entry 0.
    assert lens[1] == [11, 12, 13] and tables[1, :, 0].tolist() == [6, 6, 6]
    assert tables[2].eq(0).all()
