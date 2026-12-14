# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Kimi-K3 DSpark GQA draft: the SpecForge/SGLang DSpark speculator.

`RadixArk/Kimi-K3-DSpark` (a SpecForge DFlash checkpoint): the same
block-parallel draft and Markov head as `kimi_k3_dspark.py`, on 5 Qwen3-style
GQA layers instead of MLA. As there, the checkpoint's confidence head is not
loaded, so the draft returns no confidence. `embed_tokens` and `lm_head` are
shared from the target. The fusion width is ``len(target_layer_ids)`` (5), not
the config's ``num_target_layers`` (the target's depth).

Each layer attends non-causally over the cached context K/V followed by the
block's own K/V, with q/k RMS-normed per head BEFORE rope. The norms run here,
not in `Attention`, whose non-fused path ropes first. `k_norm` is row-wise, so
the context half can be normed when it is cached and the block half in the
block pass.

`PagedAttentionImpl` is causal on every arm, so the block pass writes with
`aiter.reshape_and_cache_flash` and reads with `unified_attention` on the
folded block: one `qlen == 1` row per request carrying its `T * G` query rows,
which the causal mask admits over every key (see `_attend_block`). The
read widens block ids to int64 before the page stride, which an entry this
wide needs.

`KimiK3DSparkGQASWA` is the released Kimi-K3.1 draft
(`Inferact/Kimi-K3.1-Pro-DSpark`, a speculators checkpoint): the same weights
layout on 5 layers of 96 q / 16 kv heads, but every layer is a CAUSAL
2048-key sliding window -- block row i sees the context's keys within the
window and block rows up to i -- with a plain theta-10000 rope, and it was
trained on the target's running prefix, as the MLA draft is.

The draft stays out of the DCP group: it is plain TP and needs no LSE merge.
It still rides the target's block ids, and under DCP one id addresses
`block_size * dcp` global positions, so its pool is entry-granular
(`blocks_per_entry = dcp`, read through `MhaKvPool.fa_views`) and every slot
and block table addressing it is in that unit.

An fp8 pool takes one per-tensor scale: `reshape_and_cache_flash` and
`unified_attention` both load a single scalar per launch. The checkpoint ships
no KV scales, so `kv_pool_spec` declares the unit scale, every layer binds one
shared 1.0, and the pool declares no per-token scale planes.
"""

import logging
from typing import ClassVar

import aiter
import torch
from aiter.rotary_embedding import get_rope
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.model_loader.weight_names import WeightsMapper
from atom.model_ops.attentions.dspark_block_attn import (
    DSparkGQABlockAttention,
    DSparkGQAWindowBlockAttention,
)
from atom.model_ops.layernorm import DualRMSNorm, RMSNorm
from atom.model_ops.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from atom.models.dspark_draft import (
    AllocationCap,
    DSparkDraftModel,
    DSparkGQADecoderLayer,
    KVCacheBinding,
    draft_quant_config,
    draft_rope_kwargs,
    linear_out,
)
from atom.models.kimi_k3_dspark import KimiK3DSparkShardedHead
from atom.models.qwen3 import Qwen3MLP
from atom.spec_decode.draft_kv import DraftKvPoolSpec, draft_kv_dtype
from atom.spec_decode.drafter import AuxCaptureSpec
from atom.spec_decode.dspark_fused_prep import saturate_kv
from atom.spec_decode.dspark_kv_store import cache_layout, norm_rope_store
from atom.spec_decode.dspark_window_ring import (
    dspark_window_ring,
    ring_block_slots,
    ring_window_avail,
)
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


def _head_dim(config) -> int:
    return getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)


class KimiK3DSparkGQAAttention(nn.Module):
    """One DSpark GQA draft layer's attention, with a second entry for context rows.

    `forward` is the block pass over the noise stream. `write_context_kv` is the
    target-derived half: it runs the same k/v projections over the projected aux
    context and scatters the result into this layer's rows of the draft's own KV
    pool, so the block pass then attends context and noise in one call.
    """

    def __init__(
        self,
        config,
        layer_num: int,
        quant_config=None,
        prefix: str = "",
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.head_dim = _head_dim(config)

        # Plain TP: the draft is outside the target's DCP group, so `o_proj`'s
        # input shard is exactly the head slice the read produces.
        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Per-head QK-norm; the context write norms k alone.
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.qk_norm = DualRMSNorm(
            self.q_norm,
            self.k_norm,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            prefix=f"{prefix}.qk_norm",
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            **draft_rope_kwargs(config, is_neox_style=True),
        )

        self.kv = KVCacheBinding(layer_num)
        self.block_attn = None
        self._fused_saturate = envs.ATOM_DSPARK_FUSED_DRAFT_PREP
        self._fused_glue = envs.ATOM_DSPARK_GQA_QKV_GLUE_FUSED
        self._glue_key = self._glue_layout = None

    def use_block_read(self, block_attn) -> None:
        """Read the block through `block_attn`, and bind only a pool it was
        built for."""
        self.block_attn = block_attn
        self.kv.check_cache = block_attn.check_cache

    def _qkv(self, hidden_states: torch.Tensor):
        qkv = linear_out(self.qkv_proj(hidden_states))
        return qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
        """One block pass: write this block's own K/V, then attend non-causally.

        Not the paged `Attention` op, which is causal on every arm and would
        mask silently.
        """
        fwd_ctx = get_forward_context()
        attn_metadata = fwd_ctx.attn_metadata

        layout = self._block_glue_layout()
        if layout is not None:
            # ATOM_DSPARK_GQA_QKV_GLUE_FUSED: norm, rope and the write in one
            # launch, the write still before the read.
            qkv = linear_out(self.qkv_proj(hidden_states))
            q = norm_rope_store(
                qkv,
                positions,
                attn_metadata.slot_mapping[: qkv.shape[0]],
                self.k_norm.weight.view(1, -1),
                self.k_norm.eps,
                self.rotary_emb.cos_cache,
                self.rotary_emb.sin_cache,
                layout,
                1,
                self.num_kv_heads,
                self.head_dim,
                q_weight=self.q_norm.weight,
                num_q_heads=self.num_heads,
            )
            o = self._attend_block(q, attn_metadata, self.kv.k_cache, self.kv.v_cache)
            return linear_out(self.o_proj(o))

        q, k, v = self._qkv(hidden_states)
        q, k = self.qk_norm(q, k)
        # Norm, then rope: the reference's order.
        q, k = self.rotary_emb(positions, q, k)

        n = q.shape[0]
        if not self.kv.bound:
            # Warmup runs before the pool is allocated, and still has to run
            # the rest of the block so profiling counts its activations.
            o = q.new_zeros((n, self.num_heads * self.head_dim))
            return linear_out(self.o_proj(o))
        k_cache, v_cache = self.kv.k_cache, self.kv.v_cache

        # The write goes FIRST: the read takes the block's own T rows out of
        # the pool with the prefix, and the next block's prefix is these rows.
        self._write_kv(k, v, attn_metadata.slot_mapping[:n], k_cache, v_cache)
        o = self._attend_block(q, attn_metadata, k_cache, v_cache)
        return linear_out(self.o_proj(o))

    def _block_glue_layout(self):
        """The bound pool's `CacheLayout` under ATOM_DSPARK_GQA_QKV_GLUE_FUSED,
        else None (the per-op path)."""
        if not (self._fused_glue and self.kv.bound):
            return None
        key = self.kv.k_cache.data_ptr()
        if key != self._glue_key:
            self._glue_layout, why = cache_layout(
                [self.kv], self.num_kv_heads, self.head_dim
            )
            self._glue_key = key
            if why is not None:
                logger.warning("ATOM_DSPARK_GQA_QKV_GLUE_FUSED off: %s", why)
        return self._glue_layout

    def _write_kv(self, k, v, slot_mapping, k_cache, v_cache) -> None:
        """Scatter K/V into this layer's rows of the pool: the block's own rows
        on the block pass, the context rows on `write_context_kv`.
        """
        if k_cache.dtype.itemsize == 1:
            # The pool's scale is 1.0 (`kv_pool_spec`), and a plain cast turns
            # an out-of-range value into NaN, which a context row -- written
            # once -- would carry for the request's life. Saturate, as the read
            # does for q.
            fmax = torch.finfo(k_cache.dtype).max
            if self._fused_saturate:
                k, v = saturate_kv(k, v, fmax)
            else:
                k = k.clamp(-fmax, fmax)
                v = v.clamp(-fmax, fmax)
        aiter.reshape_and_cache_flash(
            k.view(-1, self.num_kv_heads, self.head_dim),
            v.view(-1, self.num_kv_heads, self.head_dim),
            k_cache,
            v_cache,
            slot_mapping,
            "fp8" if k_cache.dtype.itemsize == 1 else "auto",
            self.kv.k_scale,
            self.kv.v_scale,
        )

    def _attend_block(self, q, attn_metadata, k_cache, v_cache):
        """The block's one non-causal read: aiter `unified_attention`, folded.

        Keys are `[0, context_lens[b])` of the pool, the T block rows included;
        `block_tables` is entry-granular, as the `fa_views` page is. No LSE
        merge: outside the DCP group the local read is the whole softmax.
        """
        bs = attn_metadata.block_tables.shape[0]
        o = self.block_attn(
            q.view(-1, self.num_heads, self.head_dim),
            k_cache,
            v_cache,
            attn_metadata.block_tables,
            attn_metadata.context_lens[:bs],
            self.kv.k_scale,
            self.kv.v_scale,
        )
        return o.reshape(-1, self.num_heads * self.head_dim)

    def write_context_kv(
        self,
        ctx_hidden: torch.Tensor,  # [N, hidden] projected aux context
        positions: torch.Tensor,  # [N] absolute positions
        slot_mapping: torch.Tensor,  # [N] destination slots in the draft pool
    ) -> None:
        """Project the target-derived context and cache it as this layer's K/V.

        Only the k and v rows of the fused QKV weight run: the context rows
        never need a query. The draft is BF16 (`draft_quant_config`), whose
        merged weight is the shards' rows laid end to end, so the row slice is a
        contiguous view of exactly the k and v shards.
        """
        kv = tgemm.mm(ctx_hidden, self.qkv_proj.weight[self.q_size :], None)
        k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
        # v is not normed, matching the reference.
        k = self.k_norm(k)
        # Absolute positions, so a cached row stays valid on every later step.
        k = self.rotary_emb(positions, k)
        self._write_kv(k, v, slot_mapping, self.kv.k_cache, self.kv.v_cache)


class KimiK3DSparkGQADecoderLayer(DSparkGQADecoderLayer):
    attention_cls = KimiK3DSparkGQAAttention

    def __init__(
        self,
        config,
        layer_num: int,
        quant_config=None,
        prefix: str = "",
    ):
        super().__init__()
        self.self_attn = self.attention_cls(
            config,
            layer_num,
            quant_config,
            prefix=f"{prefix}.self_attn",
        )
        # SpecForge builds this draft on a plain Qwen3 config; its MLP is Qwen3's.
        self.mlp = Qwen3MLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )


def _check_rope_covers(max_model_len: int, rope_rows: int) -> None:
    """Refuse a `max_model_len` past the draft's rope cache.

    Both passes clamp their positions to the cache's last row. Only rows past
    `max_model_len` reach the clamp: verify rows up to `mtp_k` past the
    request's last token, and block rows up to T past its anchor. The block
    rewrites those rows before it reads them, or the request has finished.
    """
    if max_model_len > rope_rows:
        raise ValueError(
            f"max_model_len {max_model_len} exceeds the DSpark GQA draft's rope "
            f"cache of {rope_rows} positions; lower --max-model-len to at "
            f"most {rope_rows}"
        )


class KimiK3DSparkGQA(KimiK3DSparkShardedHead, DSparkDraftModel):
    """The Kimi-K3 DSpark GQA draft (the RadixArk SpecForge DFlash checkpoint).

    Registered as ``K3DSparkGQAModel``, which `SpeculativeConfig.hf_config_override`
    renames the checkpoint's generic ``DSparkDraftModel`` to.

    Shares the MLA draft's TP sharding (`KimiK3DSparkShardedHead`): under
    ``ATOM_DSPARK_SHARDED_CONTEXT_PROJ`` the aux fusion ``fc`` is split by
    output column and gathered before ``hidden_norm``; under
    ``ATOM_DSPARK_SHARDED_MARKOV`` the greedy block samples off this rank's
    vocab shard of the LM head.
    """

    block_attention_is_mla = False
    kv_pool_spec = DraftKvPoolSpec()
    # The window ring this draft's KV lives in, or None for the paged pool;
    # only the sliding-window draft sets one (`dspark_window_ring`).
    window_ring = None
    # The base `_sample_block` hands the binding to the head's `sample_block`,
    # so `DSparkProposer` may arm lossless speculative sampling here.
    supports_lossless_draft = True
    decoder_layer_cls = KimiK3DSparkGQADecoderLayer

    packed_modules_mapping: ClassVar[dict[str, tuple]] = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    # The checkpoint's final norm is `norm`; the base `block_backbone` reads
    # `final_norm`. Prefix-anchored: `hidden_norm` and the layers' norms keep
    # their names.
    weights_mapper = WeightsMapper(orig_to_new_prefix={"norm.": "final_norm."})

    # confidence_head predicts a per-position accept probability and is used at
    # training time (and by SGLang for adaptive block length); ATOM runs a fixed
    # block, so it is never read. embed_tokens / lm_head are the target's.
    skip_weight_prefixes: ClassVar[list[str]] = [
        "confidence_head.",
        "embed_tokens.",
        "lm_head.",
    ]

    def __init__(self, atom_config, layer_offset: int = 0):
        super().__init__()
        config = atom_config.hf_config
        # BF16 only: `--online_quant_config` would otherwise re-quantize every
        # draft linear its exclude list misses.
        quant_config = draft_quant_config(config, draft="Kimi-K3 DSpark GQA")

        self.config = config
        self.vocab_size = int(config.vocab_size)
        self.hidden_size = config.hidden_size

        # Aux fusion: [N, hidden * len(target_layer_ids)] -> [N, hidden].
        # Replicated: the aux hidden states arrive replicated, and a
        # row-parallel split would cost an all-reduce every drafting step.
        # ATOM_DSPARK_SHARDED_CONTEXT_PROJ splits it by output column instead,
        # gathered in `project_context`.
        self.context_proj_sharded = self._can_shard_context_proj()
        fc = ColumnParallelLinear if self.context_proj_sharded else ReplicatedLinear
        self.fc = fc(
            self.hidden_size * len(config.dspark_target_layer_ids),
            self.hidden_size,
            bias=False,
            prefix="fc",
        )
        self.hidden_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)

        self.layers = nn.ModuleList(
            [
                self.decoder_layer_cls(
                    config,
                    layer_offset + i,
                    quant_config,
                    prefix=f"layers.{i}",
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        if envs.ATOM_DSPARK_GQA_AR_NORM_FUSED:
            # o_proj's and down_proj's all-reduce move into the next residual
            # add + norm (aiter's BF16 fused all-reduce + RMSNorm); both check
            # their flag at call time and ignore it at TP 1. Layer 0's input
            # norm has no residual yet, so it keeps its plain norm.
            for i, layer in enumerate(self.layers):
                layer.self_attn.o_proj.reduce_results = False
                layer.mlp.down_proj.reduce_results = False
                layer.post_attention_layernorm.fused_allreduce = True
                layer.input_layernorm.fused_allreduce = i > 0
            self.final_norm.fused_allreduce = True
        # ATOM_DSPARK_GQA_CTX_KV_FUSED: every layer's k/v weight rows and K
        # norm weight, stacked so the context rows take one GEMM and one store
        # launch. Allocated here so it is counted before the KV cache is
        # sized; filled on use (`_stacked_ctx_kv`).
        self._ctx_kv_src = self._ctx_kv_key = self._ctx_kv_layout = None
        if envs.ATOM_DSPARK_GQA_CTX_KV_FUSED:
            attn = self.layers[0].self_attn
            for name, shape, like in (
                (
                    "_ctx_kv_weight",
                    (len(self.layers) * 2 * attn.kv_size, self.hidden_size),
                    attn.qkv_proj.weight,
                ),
                (
                    "_ctx_k_norm_weight",
                    (len(self.layers), attn.head_dim),
                    attn.k_norm.weight,
                ),
            ):
                self.register_buffer(
                    name, torch.empty(shape, dtype=like.dtype), persistent=False
                )
        else:
            self._ctx_kv_weight = self._ctx_k_norm_weight = None
        # The last row of the rope cache. YaRN sizes it from
        # `original_max_position_embeddings * factor`, which equals the target's
        # default `max_model_len`, while block positions reach T past it.
        self._rope_max_row = (
            int(self.layers[0].self_attn.rotary_emb.cos_cache.shape[0]) - 1
        )
        _check_rope_covers(int(atom_config.max_model_len), self._rope_max_row + 1)
        self.init_block_fields(config)

        # Bound by `share_with_target`.
        self.embed_tokens = None
        self.lm_head = None
        self.sharded_markov = envs.ATOM_DSPARK_SHARDED_MARKOV

        # `prepare_paged_block`'s per-request allocation.
        self._alloc_cap = AllocationCap(
            int(atom_config.max_num_seqs), torch.get_default_device()
        )

        # One block read for every layer, built before any capture, for the
        # pool `draft_kv_builder` builds from the same two calls, and the
        # per-rank heads the layers project. The block is `mtp_k` rows wide,
        # which is `num_speculative_tokens`.
        self._block_attn = self._build_block_attn(atom_config, self.layers[0].self_attn)
        for layer in self.layers:
            layer.self_attn.use_block_read(self._block_attn)

    def project_context(self, taps):
        """``hidden_norm(fc(concat(taps)))``, the projection gathered from
        the ranks' columns when ``fc`` is sharded."""
        ctx = self._gather_context(linear_out(self.fc(self.concat_taps(taps))))
        return self.hidden_norm(ctx)

    def write_context_rows(self, ctx_hidden, positions, slot_mapping) -> None:
        """Under ATOM_DSPARK_GQA_CTX_KV_FUSED, after vLLM's CTXKV lever: one
        GEMM over every layer's k/v rows, then one launch for every layer's
        K norm, RoPE and cache write."""
        layout = self._ctx_kv_cache_layout() if slot_mapping is not None else None
        if layout is None:
            return super().write_context_rows(ctx_hidden, positions, slot_mapping)
        attns = [layer.self_attn for layer in self.layers]
        self._stacked_ctx_kv(attns)
        attn = attns[0]
        norm_rope_store(
            tgemm.mm(ctx_hidden, self._ctx_kv_weight, None),
            positions,
            slot_mapping,
            self._ctx_k_norm_weight,
            attn.k_norm.eps,
            attn.rotary_emb.cos_cache,
            attn.rotary_emb.sin_cache,
            layout,
            len(attns),
            attn.num_kv_heads,
            attn.head_dim,
        )

    def _ctx_kv_cache_layout(self):
        """The layers' `CacheLayout` under ATOM_DSPARK_GQA_CTX_KV_FUSED, or
        None (the per-layer path), logged once a pool."""
        attns = [layer.self_attn for layer in self.layers]
        if self._ctx_kv_weight is None or not attns[0].kv.bound:
            return None
        key = attns[0].kv.k_cache.data_ptr()
        if key != self._ctx_kv_key:
            self._ctx_kv_key = key
            layout, why = cache_layout(
                [a.kv for a in attns], attns[0].num_kv_heads, attns[0].head_dim
            )
            eps = {(a.k_norm.eps, a.rotary_emb.cos_cache.data_ptr()) for a in attns}
            if why is None and len(eps) != 1:
                layout, why = None, "layers differ in K norm eps or RoPE"
            self._ctx_kv_layout = layout
            if why is not None:
                logger.warning("ATOM_DSPARK_GQA_CTX_KV_FUSED off: %s", why)
        return self._ctx_kv_layout

    def _stacked_ctx_kv(self, attns) -> None:
        # Filled on first use, after every layer's post-load hook, and again
        # after a reload or when a layer's weight tensor is replaced.
        src = tuple(a.qkv_proj.weight.data_ptr() for a in attns)
        if src != self._ctx_kv_src:
            torch.cat(
                [a.qkv_proj.weight[a.q_size :] for a in attns], out=self._ctx_kv_weight
            )
            torch.stack([a.k_norm.weight for a in attns], out=self._ctx_k_norm_weight)
            self._ctx_kv_src = src

    def process_weights_after_loading(self) -> None:
        # Parent first: only mark the stack stale.
        self._ctx_kv_src = None

    def _build_block_attn(self, atom_config, attn):
        return DSparkGQABlockAttention(
            torch.get_default_device(),
            max_bs=int(atom_config.max_num_seqs),
            max_model_len=int(atom_config.max_model_len),
            num_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            block_rows=int(atom_config.speculative_config.num_speculative_tokens),
            head_size=attn.head_dim,
            block_size=int(self.kv_pool_spec.entry_tokens(atom_config)),
            kv_dtype=draft_kv_dtype(atom_config),
            softmax_scale=attn.head_dim**-0.5,
        )

    def prepare_paged_block(
        self,
        attn_metadata,
        block_tables,
        block_positions,  # [running_bs, T]
        slots,  # [running_bs, T] the block's KV write slots
        ctx_lens,  # [running_bs] anchor + 1 + T, read as `context_lens`
        allocated_pages,  # [>= scheduled_bs] host, blocks each request holds
        scheduled_bs: int,
        entry_tokens: int,  # tokens one block id spans, the slots' unit
    ) -> None:
        """Keep the block inside the blocks each request was allocated.

        The block writes up to T positions past the anchor, which can run past
        the scheduler's allocation; that table column reads as block 0, another
        request's entry. Such positions are neither written (slot -1) nor read
        (the context is capped at the allocation), as MiniMax-M3.1's draft does.
        """
        alloc = self._alloc_cap.apply(
            allocated_pages, scheduled_bs, block_positions, slots, entry_tokens
        )
        torch.minimum(ctx_lens, alloc, out=ctx_lens)

    # -- the target feature this draft was trained on ----------------------

    def target_aux_capture_spec(self, layer_ids, hidden_size, target_layers):
        """Tap the target's AGGREGATE stream, not its running prefix.

        Kimi-K3 does not carry a plain pre-norm residual stream. It carries a
        BANK of per-``attn_res_block_size`` snapshots plus a RUNNING PREFIX,
        recombined at each attn-residual site by a softmax mixture over the
        bank plus the prefix (`AttnRes`). ATOM's generic aux tap reconstructs
        the prefix alone (`KimiDecoderLayer.aux_hidden_state`) and discards the
        bank.

        This checkpoint was trained on the mixture the NEXT target layer forms,
        so that is the feature it has to see; the target layer reconstructs it
        (`KimiDecoderLayer.aggregate_hidden_state`). It is a per-draft
        contract: the MLA draft (`KimiK3DSpark`) wants the raw prefix, and gets
        it by not implementing this method.
        """
        # lid -> the layer that scores lid's aggregate. Keyed by the layer's OWN
        # `layer_idx`, which is what the extract can read back off the module it
        # is handed: a module int attribute, which Dynamo constant-folds inside
        # the target's traced region, where an `id()`-keyed lookup would
        # graph-break.
        taps: dict[int, nn.Module] = {}
        for lid in layer_ids:
            if lid == -1:
                continue  # the embedding tap: no mixture below the first layer
            # Anything else that cannot form the aggregate would leave this tap
            # on the prefix, a feature the checkpoint was not trained on.
            if not 0 <= lid < len(target_layers) - 1:
                raise ValueError(
                    f"DSpark GQA aggregate tap on target layer {lid}: needs a "
                    f"successor layer in a {len(target_layers)}-layer stack"
                )
            # The checkpoint arch is generic (see `hf_config_override`), so the
            # target is checked here, where its layers are known.
            if not hasattr(target_layers[lid], "check_aggregate_source"):
                raise ValueError(
                    "The Kimi-K3 DSpark GQA draft serves a Kimi-K3 target only; "
                    f"target layer {lid} is {type(target_layers[lid]).__name__}"
                )
            if target_layers[lid].layer_idx != lid:
                raise ValueError(
                    f"DSpark GQA aggregate tap on target layer {lid}: the stack's "
                    f"layer {lid} has layer_idx {target_layers[lid].layer_idx}"
                )
            target_layers[lid].check_aggregate_source(target_layers[lid + 1])
            taps[lid] = target_layers[lid + 1]

        if taps:
            logger.info(
                "DSpark GQA aggregate tap armed on target layers %s", sorted(taps)
            )

        def extract(output, block):
            # The base hook copies the mix in place into the same fixed capture
            # buffer the prefix would have filled, so cudagraph capture is
            # unaffected.
            return block.aggregate_hidden_state(output, taps[block.layer_idx])

        return AuxCaptureSpec(layer_ids, hidden_size, extract)

    def write_context_kv(
        self, taps, positions, slot_mapping=None, pcp_num_tokens=None
    ) -> None:
        # Verify rows reach `mtp_k` past the request's last token, so past the
        # rope cache near `max_model_len` (`_check_rope_covers`). Out of place:
        # `positions` is the target's.
        super().write_context_kv(
            taps,
            positions.clamp(max=self._rope_max_row),
            slot_mapping,
            pcp_num_tokens,
        )

    # -- DSparkDraftModel contract ----------------------------------------

    def rope_positions(self, positions):
        # Block positions run T past `max_model_len`, so they pass the cache in
        # the last T of a max-length context, whose drafts cannot be verified
        # anyway (`_check_rope_covers`).
        return positions.clamp(max=self._rope_max_row)


class KimiK3DSparkGQASWAAttention(KimiK3DSparkGQAAttention):
    """A causal sliding-window layer: each block row attends the last
    ``sliding_window`` keys up to itself (`DSparkGQAWindowBlockAttention`)."""

    def _attend_block(self, q, attn_metadata, k_cache, v_cache):
        o = self.block_attn(
            q.view(-1, self.num_heads, self.head_dim),
            k_cache,
            v_cache,
            self.kv.k_scale,
            self.kv.v_scale,
        )
        return o.reshape(-1, self.num_heads * self.head_dim)


class KimiK3DSparkGQASWADecoderLayer(KimiK3DSparkGQADecoderLayer):
    attention_cls = KimiK3DSparkGQASWAAttention


class KimiK3DSparkGQASWA(KimiK3DSparkGQA):
    """The released Kimi-K3.1 DSpark draft (`Inferact/Kimi-K3.1-Pro-DSpark`).

    Registered as ``K3DSparkGQASWAModel``, which `atom.config` names the
    speculators checkpoint after flattening its config. Same weights and pool
    as the RadixArk draft; the block read is causal over a window of
    ``config.sliding_window`` keys, and the feature is the target's running
    prefix.
    """

    decoder_layer_cls = KimiK3DSparkGQASWADecoderLayer
    # Trained on vLLM's default Kimi-K3 aux capture (`prefix_only`), the
    # running prefix the generic tap reconstructs, not on the aggregate the
    # RadixArk checkpoint reads.
    target_aux_capture_spec = None

    def _build_block_attn(self, atom_config, attn):
        ring = self.window_ring = dspark_window_ring(atom_config)
        if ring is not None:
            built = (len(self.layers), attn.num_kv_heads, attn.head_dim)
            wanted = (ring.layers, ring.kv_heads, ring.head_dim)
            if built != wanted or ring.window != int(self.config.sliding_window):
                raise ValueError(
                    f"the DSpark window ring was sized for (layers, kv heads, "
                    f"head dim) {wanted} and window {ring.window}, but the draft "
                    f"built {built} and window {self.config.sliding_window}"
                )
        if ring is not None and envs.ATOM_DSPARK_SWA_FLYDSL:
            read = self._build_flydsl_ring_read(atom_config, attn, ring)
            if read is not None:
                return read
        return DSparkGQAWindowBlockAttention(
            torch.get_default_device(),
            max_bs=int(atom_config.max_num_seqs),
            num_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            block_rows=int(atom_config.speculative_config.num_speculative_tokens),
            head_size=attn.head_dim,
            block_size=(
                ring.page_tokens
                if ring is not None
                else int(self.kv_pool_spec.entry_tokens(atom_config))
            ),
            kv_dtype=ring.kv_dtype if ring is not None else draft_kv_dtype(atom_config),
            softmax_scale=attn.head_dim**-0.5,
            window=int(self.config.sliding_window),
        )

    def _build_flydsl_ring_read(self, atom_config, attn, ring):
        """The ring read on the FlyDSL SWA GQA kernel (``ATOM_DSPARK_SWA_FLYDSL``),
        or None, with the reason logged, where the kernel cannot serve it."""
        from atom.model_ops.attentions.dspark_swa_flydsl import (
            DSparkGQAWindowFlyDSLRingRead,
            flydsl_swa_config_reason,
        )

        block_rows = int(atom_config.speculative_config.num_speculative_tokens)
        window = int(self.config.sliding_window)
        reason = flydsl_swa_config_reason(
            num_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            head_size=attn.head_dim,
            block_rows=block_rows,
            window=window,
            kv_dtype=ring.kv_dtype,
            page_tokens=ring.page_tokens,
        )
        if reason is not None:
            logger.warning(
                "ATOM_DSPARK_SWA_FLYDSL: the FlyDSL SWA GQA kernel cannot read "
                "this draft (%s); using aiter unified_attention",
                reason,
            )
            return None
        logger.info(
            "DSpark window ring read: FlyDSL SWA GQA kernel (window %d, %d block "
            "rows, %d/%d heads, %s ring, bf16 q)",
            window,
            block_rows,
            attn.num_heads,
            attn.num_kv_heads,
            ring.kv_dtype,
        )
        return DSparkGQAWindowFlyDSLRingRead(
            torch.get_default_device(),
            max_bs=int(atom_config.max_num_seqs),
            num_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            block_rows=block_rows,
            head_size=attn.head_dim,
            page_tokens=ring.page_tokens,
            ring_tokens=ring.ring_tokens,
            kv_dtype=ring.kv_dtype,
            softmax_scale=attn.head_dim**-0.5,
            window=window,
        )

    def prepare_ring_block(
        self,
        row_slots,  # [running_bs] each request's state slot, -1 for none
        anchors,  # [running_bs] each request's last context position
        block_positions,  # [running_bs, T]
        slots,  # [running_bs, T] out: the block rows' ring slots
        scheduled_bs: int,
        tags,  # [state slots, R] int32
        tag_store,  # tags' flat storage, one dump element past them
    ) -> None:
        """The block over the window ring: its rows' write slots, their tags
        cleared (a block row is not a context row), and every row's window cut
        to what its request's ring holds (`ring_window_avail`)."""
        ring = self.window_ring
        ring_block_slots(
            row_slots, block_positions, scheduled_bs, ring.ring_tokens, slots
        )
        dump = tag_store.shape[0] - 1
        tag_store.index_fill_(0, torch.where(slots >= 0, slots, dump).view(-1), -1)
        avail = ring_window_avail(tags, row_slots, anchors, ring.window)
        self._block_attn.prepare_ring(
            row_slots, block_positions, avail, scheduled_bs, ring.pages
        )

    @property
    def ring_block_fusable(self) -> bool:
        """Whether `prepare_ring_block_fused` serves this draft's block read."""
        return self.window_ring is not None and hasattr(
            self._block_attn, "prepare_ring_fused"
        )

    def prepare_ring_block_fused(
        self,
        row_slots,
        anchors,
        block_positions,  # [running_bs, T] out
        slots,
        ctx_lens,  # [running_bs] out: anchor + 1 + T
        scheduled_bs: int,
        tags,
        tag_store,
    ) -> None:
        """`prepare_ring_block`, plus the block positions and ctx_lens, in one
        launch (``ATOM_DSPARK_FUSED_DRAFT_PREP``)."""
        self._block_attn.prepare_ring_fused(
            row_slots,
            anchors,
            block_positions,
            slots,
            ctx_lens,
            scheduled_bs,
            tags,
            tag_store,
            self.window_ring.pages,
        )

    def prepare_paged_block(
        self,
        attn_metadata,
        block_tables,
        block_positions,
        slots,
        ctx_lens,
        allocated_pages,
        scheduled_bs: int,
        entry_tokens: int,
    ) -> None:
        """Cap the block at each request's allocation, then cut every row's
        window out of its request's table."""
        super().prepare_paged_block(
            attn_metadata,
            block_tables,
            block_positions,
            slots,
            ctx_lens,
            allocated_pages,
            scheduled_bs,
            entry_tokens,
        )
        self._block_attn.prepare(block_tables, block_positions, ctx_lens, scheduled_bs)
