# SPDX-License-Identifier: MIT
"""AITER's MegaMoeTP (ag_rs) on Kimi-K3's row-sharded eager prefill steps (TP).

With ATOM_KIMI_K3_MEGA_MOE_PREFILL=1, an eager row-sharded step of at least
ATOM_KIMI_K3_MEGA_MOE_PREFILL_MIN_TOKENS rows runs the routed latent experts as
one MegaMoeTP launch per layer on this rank's rows: the router and the latent
down projection run on this rank's rows only (no gather of them), the top-k on
those rows, and the kernel gathers the MXFP4 rows, runs both GEMMs, combines in
BF16 and reduce-scatters the BF16 latent back to this rank's rows. That replaces
the front gather, the replicated fused_moe and the routed reduce-scatter.

Precision (SemiAnalysis week-1 policy): comm_dtype "bf16" keeps the combine and
the reduce-scatter in BF16; the dispatch rows are MXFP4 (MX dispatch
quantization is allowed), the activations A4W4 as fused_moe's.

One runtime (its symmetric memory, SDMA queues and compiled kernels) is shared
by every MoE layer and built on the first step that takes it; every TP rank runs
the same eager steps, so the build (a collective) is reached together. The
kernel is persistent and needs the whole GPU: no side-stream work may overlap
it, so ATOM_KIMI_K3_ROW_SHARD_SIDE_RS is not used on the steps it takes.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import torch

from atom.utils import envs

logger = logging.getLogger("atom")

# AITER's largest big-M tier, in local tokens.
MAX_LOCAL_TOKENS = 8192
# launches between two reads of the sticky timeout bits (async copies; with
# ATOM_KIMI_K3_MEGA_MOE_SYNC_CHECK=1 host syncs)
CHECK_EVERY = 64


@lru_cache(maxsize=1)
def _log_enabled(tokens: int, local: int):
    logger.info(
        "Kimi-K3 MegaMoE prefill: MegaMoeTP (ag_rs, bf16 comm) takes eager "
        "row-sharded steps from %d rows (first: %d local rows)",
        envs.ATOM_KIMI_K3_MEGA_MOE_PREFILL_MIN_TOKENS,
        local,
    )


@lru_cache(maxsize=1)
def _log_side_rs_ignored():
    logger.warning(
        "Kimi-K3 MegaMoE prefill: ATOM_KIMI_K3_ROW_SHARD_SIDE_RS is not used on "
        "the steps MegaMoE takes (its kernel needs the whole GPU)"
    )


@lru_cache(maxsize=4)
def _log_refused(reason: str):
    logger.error("Kimi-K3 MegaMoE prefill refused: %s", reason)


def shuffled_scale_shape(rows: int, cols: int) -> tuple[int, int]:
    """The shape aiter's shuffle_scale (the MXFP4 MoE's e8m0 scale shuffle)
    gives a [rows, cols] scale: rows padded to 256, columns to 8. Kimi-K3's w2
    scale at TP8 is [896 * 3584, 12] raw, [896 * 3584, 16] shuffled; MegaMoeTP
    reads that padded layout (it takes fp4_utils.e8m0_shuffle's output)."""
    return (-(-rows // 256) * 256, -(-cols // 8) * 8)


def unsupported_layer(experts) -> str | None:
    """Why MegaMoeTP cannot run this FusedMoE layer's routed experts, or None."""
    from aiter import ActivationType, QuantType, dtypes

    from atom.model_ops.moe import Mxfp4MoEMethod

    method = experts.quant_method
    if (
        type(method) is not Mxfp4MoEMethod
        or method.quant_type != QuantType.per_1x32
        or method.quant_dtype != dtypes.fp4x2
        or method.is_guinterleave
        or method.use_triton
        or method.fused_experts is not None
        or method.hidden_pad != 0
        or method.intermediate_pad != 0
    ):
        return "needs MXFP4 FlyDSL experts without Triton MoE, GU interleave or padding"
    layout = experts.expert_layout
    if (
        experts.reduce_results
        or layout.uses_dispatch_remap
        or layout.shared_is_routed
        or experts.num_fused_shared_experts
    ):
        return "needs unreduced experts without remapping or fused shared experts"
    if (
        experts.activation != ActivationType.Situv2
        or experts.apply_router_weight_on_input
        or experts.w13_bias is not None
        or experts.w2_bias is not None
    ):
        return "needs SiTUv2 experts without biases"
    return weight_layout_mismatch(experts)


def weight_layout_mismatch(experts) -> str | None:
    """Which of the layer's MXFP4 weights / scales is not in the layout
    MegaMoeTP reads (shuffled weights, shuffle_scale'd scales), or None."""
    hidden = experts.hidden_size
    inter = experts.intermediate_size_per_partition
    n = experts.local_num_experts
    for name, shape in (
        ("w13_weight", (n, 2 * inter, hidden // 2)),
        ("w2_weight", (n, hidden, inter // 2)),
        ("w13_weight_scale", shuffled_scale_shape(n * 2 * inter, hidden // 32)),
        ("w2_weight_scale", shuffled_scale_shape(n * hidden, inter // 32)),
    ):
        value = getattr(experts, name)
        if (
            tuple(value.shape) != shape
            or value.element_size() != 1
            or (name.endswith("weight") and not getattr(value, "is_shuffled", False))
        ):
            return (
                f"{name} has an incompatible layout ({tuple(value.shape)}, "
                f"{value.element_size()} B, want {shape})"
            )
    return None


# the big-M kernel's local rows are multiples of this (AITER's PAD): its smallest batch
BIGM_PAD = 64


def _memory_options(config_cls, world_size: int) -> dict:
    """MegaMoeTPConfig fields that keep what MegaMoE takes out of the KV budget down to what
    these steps use: only the big-M kernel runs (takes_local), so the small engine is sized
    for batches below PAD local rows only (bigm_min_tokens: big-M from PAD local rows on;
    every step this module takes has >= ATOM_KIMI_K3_MEGA_MOE_PREFILL_MIN_TOKENS rows and
    ran big-M already), and no fused tail is taken, so the big-M arena's rows-gather
    region is left out (bigm_rows_gather, AITER builds that have it)."""
    opts = {"bigm_min_tokens": BIGM_PAD * world_size}
    if "bigm_rows_gather" in getattr(config_cls, "__dataclass_fields__", {}):
        opts["bigm_rows_gather"] = False
    return opts


def _pinned_int64(n: int) -> torch.Tensor:
    """A pinned host buffer for the async copies of the timeout bits."""
    return torch.zeros(n, dtype=torch.int64).pin_memory()


def _weights(experts):
    return {
        "w1": experts.w13_weight,
        "w1_scale": experts.w13_weight_scale,
        "w2": experts.w2_weight,
        "w2_scale": experts.w2_weight_scale,
    }


class TPMegaMoE:
    """The shared runtime and the per-layer launch."""

    def __init__(self, runtime, shared_rs=None):
        self.runtime = runtime
        # AITER's SdmaReduceScatter for the shared-expert partial, or None (NCCL)
        self.shared_rs = shared_rs
        self.launches = 0
        # async read of the sticky timeout bits: pinned host copy + its event
        self._bits_host = None
        self._bits_copied = None
        self._bits_pending = False

    @staticmethod
    def build(
        experts, tp_group, max_local_tokens: int, shared_cols: int = 0
    ) -> TPMegaMoE:
        """shared_cols > 0: also an SDMA reduce-scatter of [rows, shared_cols]
        partials (the shared experts'), up to max_local_tokens * tp rows."""
        from aiter.ops.flydsl.mega_moe_tp import MegaMoeTP, MegaMoeTPConfig
        from aiter.ops.flydsl.moe_common import (
            DEFAULT_SITUV2_BETA,
            DEFAULT_SITUV2_LINEAR_BETA,
        )

        runtime = MegaMoeTP(
            MegaMoeTPConfig(
                rank=tp_group.rank_in_group,
                world_size=tp_group.world_size,
                model_dim=experts.hidden_size,
                inter_dim=experts.intermediate_size_per_partition,
                experts=experts.local_num_experts,
                topk=experts.top_k,
                max_local_tokens=max_local_tokens,
                activation=experts.activation,
                # fused_moe's SiTUv2 constants (ATOM passes none to it either)
                beta=DEFAULT_SITUV2_BETA,
                linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
                comm_mode="ag_rs",
                comm_dtype="bf16",
                ar_gather="bf16",
                act_dtype="fp4",
                **_memory_options(MegaMoeTPConfig, tp_group.world_size),
            ),
            **_weights(experts),
            group=tp_group.cpu_group,
            device=experts.w13_weight.device,
        )
        # Compiles every big-M kernel a step up to max_local_tokens launches and
        # runs each once, so no step compiles while serving.
        runtime.prepare([])
        shared_rs = None
        if shared_cols:
            from aiter.ops.flydsl.kernels.mega_moe_tp.sdma_rs import SdmaReduceScatter

            shared_rs = SdmaReduceScatter(
                max_rows=max_local_tokens * tp_group.world_size,
                cols=shared_cols,
                group=tp_group.cpu_group,
                device=experts.w13_weight.device,
            )
        return TPMegaMoE(runtime, shared_rs)

    def shared_send_rows(self, rows: int) -> torch.Tensor:
        """Where the shared experts' partial of a `rows`-row step goes (its first
        `rows` rows): the SDMA reduce-scatter's send buffer."""
        return self.shared_rs.send_rows(rows)

    def start_shared(self, rows: int) -> None:
        """Post the shared partial's rows to every peer (SDMA engines, no CU):
        they move while the MegaMoeTP launch runs."""
        self.shared_rs.start(rows)

    def finish_shared(self) -> torch.Tensor:
        """This rank's rows of the reduced shared partial (BF16, fp32 sum). The
        sticky wait bit of earlier calls is read (a host sync) every
        CHECK_EVERY calls, with the MegaMoeTP launches' check (by default
        through the async copy of check_async, no host sync)."""
        if (
            envs.ATOM_KIMI_K3_MEGA_MOE_SYNC_CHECK
            and self.launches % CHECK_EVERY == 1
            and self.shared_rs.poll_errors()
        ):
            raise RuntimeError(
                "Kimi-K3 MegaMoE prefill: an SDMA reduce-scatter wait timed out; "
                "the output of a recent step is invalid"
            )
        return self.shared_rs.finish()

    def takes_local(self, local_rows: int) -> bool:
        """Only the big-M kernel: the small engine's batches would compile on
        first use and their configs are not tuned for this shape."""
        return self.runtime.launch_config(local_rows) is None

    def check(self):
        """Raise if an earlier launch's wait timed out (host sync: eager only)."""
        bits = self.runtime.poll_errors()
        if bits:
            raise RuntimeError(
                f"Kimi-K3 MegaMoE prefill: a MegaMoeTP wait timed out (error bits "
                f"{bits:#x}); the output of a recent step is invalid"
            )

    def check_async(self):
        """Raise if an earlier launch's wait (MegaMoeTP's or the SDMA
        reduce-scatter's) timed out, without a host sync: the sticky bits are
        copied to pinned host memory (async) and read once that copy has landed,
        at a later check. A timeout then surfaces one or two checks late; it
        invalidates the outputs since it either way and is fatal."""
        if self._bits_pending and self._bits_copied.query():
            self._bits_pending = False
            bits, sdma = (int(v) for v in self._bits_host.tolist())
            if bits or sdma:
                raise RuntimeError(
                    "Kimi-K3 MegaMoE prefill: a wait timed out (MegaMoeTP error "
                    f"bits {bits:#x}, SDMA reduce-scatter {sdma}); the output of a "
                    "recent step is invalid"
                )
        if self._bits_pending:
            return
        flag = self.runtime.error_flag().reshape(-1)[:1].to(torch.int64)
        sdma = (
            self.shared_rs.err.reshape(-1)[:1].to(torch.int64)
            if self.shared_rs is not None
            else torch.zeros_like(flag)
        )
        if self._bits_host is None:
            self._bits_host = _pinned_int64(2)
            self._bits_copied = torch.cuda.Event()
        self._bits_host.copy_(torch.cat([flag, sdma]), non_blocking=True)
        self._bits_copied.record()
        self._bits_pending = True

    def routed_rows(self, experts, latent_rows, logits_rows) -> torch.Tensor:
        """This rank's rows of the TP-reduced routed latent [rows, hidden]."""
        from atom.model_ops.moe import _select_logical

        layout = experts.expert_layout
        weights, ids = _select_logical(
            experts, latent_rows, logits_rows, layout.num_routed, 0
        )
        weights, ids = experts.quant_method.place_experts(experts, weights, ids)
        if self.launches % CHECK_EVERY == 0:
            if envs.ATOM_KIMI_K3_MEGA_MOE_SYNC_CHECK:
                self.check()
            else:
                self.check_async()
        self.runtime.set_weights(**_weights(experts))
        out = latent_rows.new_empty(latent_rows.shape)
        self.runtime.forward(
            latent_rows.contiguous(),
            weights.to(torch.float32),
            ids.to(torch.int32),
            out=out,
        )
        self.launches += 1
        return out


_RUNTIME: dict = {}


def get(experts, rows, shared_cols: int = 0) -> TPMegaMoE | None:
    """The shared runtime if MegaMoE takes this eager row-sharded step, else None.

    shared_cols: the shared experts' output width; with
    ATOM_KIMI_K3_MEGA_MOE_SHARED_SDMA (on) the runtime then also reduce-scatters
    their partial on SDMA engines beside the MegaMoeTP launch.

    `rows` is the step's SequenceParallel; the gate depends only on the step's
    row count and the configuration, so every TP rank decides alike.
    """
    if not envs.ATOM_KIMI_K3_MEGA_MOE_PREFILL:
        return None
    if rows.num_tokens < envs.ATOM_KIMI_K3_MEGA_MOE_PREFILL_MIN_TOKENS:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    from atom.utils.forward_context import get_forward_context

    if get_forward_context().in_hipgraph:
        return None
    key = experts.w13_weight.device
    mega = _RUNTIME.get(key)
    if mega is None:
        reason = unsupported_layer(experts)
        if reason is None:
            from aiter.ops.flydsl.mega_moe_tp import mega_moe_tp_supported

            if not mega_moe_tp_supported():
                reason = "MegaMoeTP needs gfx950"
        if reason is not None:
            # The switch asks for MegaMoE: a silent fallback would let an A/B
            # measure the native path twice. Every TP rank sees the same layer.
            _log_refused(reason)
            raise RuntimeError(f"ATOM_KIMI_K3_MEGA_MOE_PREFILL=1: {reason}")
        from aiter.dist.parallel_state import get_tp_group

        from atom.config import get_current_atom_config

        tp = get_tp_group()
        mbt = get_current_atom_config().max_num_batched_tokens
        local = min(-(-mbt // tp.world_size), MAX_LOCAL_TOKENS)
        sdma = shared_cols if envs.ATOM_KIMI_K3_MEGA_MOE_SHARED_SDMA else 0
        mega = _RUNTIME[key] = TPMegaMoE.build(experts, tp, local, sdma)
    if not mega.takes_local(rows.chunk):
        return None
    if rows.side_rs:
        _log_side_rs_ignored()
    _log_enabled(rows.num_tokens, rows.chunk)
    return mega


def close_all():
    """Collective over the TP group: free the runtimes' IPC memory and queues."""
    for mega in _RUNTIME.values():
        if mega is not None:
            if mega.shared_rs is not None:
                mega.shared_rs.close()
            mega.runtime.close()
    _RUNTIME.clear()
