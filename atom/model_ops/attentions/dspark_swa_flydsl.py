# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The released Kimi-K3.1 DSpark draft's window read on the FlyDSL SWA GQA
kernel, over the window ring (``ATOM_DSPARK_SWA_FLYDSL=1``).

`DSparkGQAWindowBlockAttention` reads each block row as its own one-query
sequence through aiter ``unified_attention``. `DSparkGQAWindowFlyDSLRingRead`
reads a request's T block rows in one workgroup per (request, kv head, key
split) instead: vLLM's ``KIMI_K3_FLYDSL_SWA_GQA`` kernel
(`flydsl_swa_gqa_gfx950`, vendored) plus its Triton split combine. The query
stays bf16 over an fp8 ring (the kernel widens fp8 K/V to bf16 exactly and
folds the per-tensor scales into the softmax scale and the output), so this
read never quantizes q.

The kernel addresses keys by absolute position through a per-request page
table, and a request's rows sit at ``seq_len - T .. seq_len - 1``. The ring
holds position ``p`` of the request in slot ``s`` at ring row
``s * R + p % R`` (``R = pages * E``), which only depends on ``p mod R``. So
the read hands the kernel every position shifted down by
``shift = R * floor(first / R)`` (``first`` = the first key of row 0's
window): the masks only compare positions with each other, the ring row of a
shifted position is the same, and the shifted keys of all T rows lie in
``[0, R + W + T)``. One page table of ``cdiv(R + W + T, E) + 1`` columns per
request, ``s * pages + (j mod pages)``, then covers every read, whatever the
context length.

The ring's tags (`ring_window_avail`) give each request the first position
from which its ring holds every context key up to the anchor; the kernel's
``KMIN`` lower bound drops keys before it (none in a normal step). Where the
ring misses keys, this read keeps every key from ``avail`` on, while the
unified_attention read starts at ``avail`` rounded up to a page.

Pad requests (``>= scheduled_bs`` or without a slot) get ``seq_len = 0``: the
kernel skips them and the combine writes zeros for their rows.

CUDA graphs: the grid depends only on the batch, the partials are one buffer
sized at construction for ``max_bs`` requests, nothing reads a device value
back, and `warmup` compiles both tile configs (and the combine's
specializations) before any capture.
"""

from __future__ import annotations

import functools
import logging

import torch
import triton
import triton.language as tl

from atom.spec_decode.dspark_fused_prep import fill_ring_block_fused

logger = logging.getLogger("atom")

HEAD_DIM = 64
QUERY_GROUP = 6
MAX_ROWS = 16
LOG2E = 1.4426950408889634
# From this many requests, 3-5 rows a request (2 query tiles) walk 8 key tiles
# a workgroup, not 4 (vLLM's measurement on MI355X).
TPC8_MIN_REQS = 5


def tile_config(rows: int, num_reqs: int) -> tuple[int, int]:
    """(query tiles, key tiles per workgroup) for ``num_reqs`` requests of
    ``rows`` rows, as vLLM's ``flydsl_swa_gqa._config``."""
    nt = (rows * QUERY_GROUP + 15) // 16
    if nt > 3:
        tpc = 2
    elif nt == 2 and num_reqs >= TPC8_MIN_REQS:
        tpc = 8
    else:
        tpc = 4
    return nt, tpc


def num_splits(window: int, rows: int, tiles_per_cta: int) -> int:
    max_tiles = (window - 1 + rows + 15) // 16 + 1
    return (max_tiles + tiles_per_cta - 1) // tiles_per_cta


def ring_table_cols(ring_tokens: int, window: int, rows: int, page_tokens: int) -> int:
    """Page-table columns that cover the shifted keys ``[0, R + W + T)``."""
    return (ring_tokens + window + rows + page_tokens - 1) // page_tokens + 1


@functools.cache
def _flydsl_import_error() -> str | None:
    try:
        import flydsl.compiler
        import flydsl.expr  # noqa: F401

        from atom.model_ops.attentions import flydsl_swa_gqa_gfx950  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return None


def _is_gfx950() -> bool:
    try:
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    except Exception:  # noqa: BLE001
        return False
    return arch.split(":")[0] == "gfx950"


def flydsl_swa_config_reason(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    block_rows: int,
    window: int,
    kv_dtype: torch.dtype,
    page_tokens: int,
    check_device: bool = True,
) -> str | None:
    """Why the deployment cannot read through the FlyDSL kernel (None: it can)."""
    if head_size != HEAD_DIM:
        return f"head size {head_size} != {HEAD_DIM}"
    if num_heads != num_kv_heads * QUERY_GROUP:
        return f"{num_heads} q heads over {num_kv_heads} kv heads, not a group of {QUERY_GROUP}"
    if not 1 <= block_rows <= MAX_ROWS:
        return f"{block_rows} block rows (1-{MAX_ROWS})"
    if window <= 0:
        return "no sliding window"
    if kv_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return f"KV dtype {kv_dtype} is neither bf16 nor fp8 e4m3fn"
    if page_tokens % 16:
        return f"ring page of {page_tokens} tokens is not a multiple of 16"
    if check_device and not _is_gfx950():
        return "not a gfx950 GPU"
    err = _flydsl_import_error()
    if err is not None:
        return f"FlyDSL unavailable ({err})"
    return None


@functools.cache
def _launcher(num_kv_heads, n_qtiles, tiles_per_cta, window, kv_fp8):
    from atom.model_ops.attentions.flydsl_swa_gqa_gfx950 import build_swa_gqa_module

    return build_swa_gqa_module(
        qg=QUERY_GROUP,
        num_kv_heads=num_kv_heads,
        n_qtiles=n_qtiles,
        tiles_per_cta=tiles_per_cta,
        window=window,
        kv_fp8=kv_fp8,
    )


def _run_compiled(launcher, *args) -> None:
    """Reuse the compiled callable of a factory-style host launcher (vLLM's
    ``flydsl_kernels._run_compiled``)."""
    import flydsl.compiler as flyc
    from flydsl.utils import env

    if env.compile.compile_only:
        flyc.compile(launcher, *args)
        return
    compiled = getattr(launcher, "_cf", None)
    if compiled is not None:
        compiled(*args)
        return
    # flyc.compile executes once; do not launch its result again on this call.
    launcher._cf = flyc.compile(launcher, *args)


@triton.jit
def _swa_gqa_combine(
    out_ptr,
    po_ptr,
    pml_ptr,
    qsl_ptr,
    sl_ptr,
    vsc_ptr,
    stride_ot,
    stride_oh,
    n_split,
    max_rows,
    QG: tl.constexpr,
    NP: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    TPC: tl.constexpr,
    W: tl.constexpr,
    S_PAD: tl.constexpr,
    HAS_VSC: tl.constexpr,
):
    # vLLM's combine: one program per (request row, q head), all of its splits
    # in one load. The split range is the kernel's (it does not depend on KMIN:
    # keys below it are masked inside their split).
    pid = tl.program_id(0)
    r = pid // max_rows
    row = pid - r * max_rows
    h = tl.program_id(1)
    q_start = tl.load(qsl_ptr + r)
    q_len = tl.load(qsl_ptr + r + 1) - q_start
    if row >= q_len:
        return
    seq_len = tl.load(sl_ptr + r)
    p0 = seq_len - q_len
    t_lo = tl.maximum(p0 - (W - 1), 0) // 16
    t_hi = (seq_len - 1) // 16
    n_act = tl.maximum((t_hi - t_lo + TPC) // TPC, 0)
    # A request with no keys (seq_len 0: a pad request) ran no split. Triton's
    # integer division truncates toward zero, so (seq_len - 1) // 16 is 0, not
    # -1, there: without this its rows would combine a stale split.
    n_act = tl.where(seq_len > 0, n_act, 0)

    kvh = h // QG
    n = row * QG + (h - kvh * QG)
    cta0 = (r * KVH + kvh) * n_split
    s = tl.arange(0, S_PAD)
    smask = s < n_act
    m_off = (cta0 + s) * 2 * NP + n
    m = tl.load(pml_ptr + m_off, mask=smask, other=float("-inf"))
    m_max = tl.max(m, axis=0)
    m_max = tl.where(m_max > float("-inf"), m_max, 0.0)
    w = tl.exp2(m - m_max)
    l_sum = tl.sum(tl.load(pml_ptr + m_off + NP, mask=smask, other=0.0) * w, axis=0)
    d = tl.arange(0, D)
    o = tl.load(
        po_ptr + ((cta0 + s) * NP + n)[:, None] * D + d[None, :],
        mask=smask[:, None],
        other=0.0,
    )
    acc = tl.sum(o * w[:, None], axis=0)
    scale = tl.where(l_sum > 0.0, 1.0 / l_sum, 0.0)
    if HAS_VSC:
        scale = scale * tl.load(vsc_ptr)
    tl.store(
        out_ptr + (q_start + row) * stride_ot + h * stride_oh + d,
        (acc * scale).to(out_ptr.dtype.element_ty),
    )


def fill_ring_shifted(
    row_slots: torch.Tensor,  # [bs] state slot, -1 for none
    block_positions: torch.Tensor,  # [bs, T], row i at block_positions[:, 0] + i
    avail: torch.Tensor,  # [bs] `ring_window_avail`
    scheduled_bs: int,
    window: int,
    ring_tokens: int,
    page_tokens: int,
    seq_lens: torch.Tensor,  # [>= bs] out, int32: shifted last position + 1
    kmin: torch.Tensor,  # [>= bs] out, int32: shifted first readable key
    tables: torch.Tensor,  # [>= bs, NCOL] out, int32 ring pages
) -> None:
    """The kernel's per-request metadata over the ring (see the module doc).
    Pure torch, so the arithmetic is testable without the GPU stack."""
    bs, T = block_positions.shape
    pages = ring_tokens // page_tokens
    ncol = tables.shape[1]
    pos = block_positions.to(torch.int64)
    first = (pos[:, 0] - window + 1).clamp(min=0)
    shift = torch.div(first, ring_tokens, rounding_mode="floor") * ring_tokens
    slot = row_slots.to(torch.int64)
    pad = slot < 0
    if scheduled_bs < bs:
        pad = pad.clone()
        pad[scheduled_bs:] = True
    sl = seq_lens[:bs]
    sl.copy_(pos[:, T - 1] + 1 - shift)
    sl.masked_fill_(pad, 0)
    km = kmin[:bs]
    km.copy_(avail.to(torch.int64) - shift)
    km.masked_fill_(pad, 0)
    cols = torch.remainder(torch.arange(ncol, device=pos.device), pages)
    tb = tables[:bs]
    tb.copy_(slot.clamp(min=0).view(bs, 1) * pages + cols.view(1, ncol))
    tb.masked_fill_(pad.view(bs, 1), 0)


class DSparkGQAWindowFlyDSLRingRead:
    """The window ring read on the FlyDSL SWA GQA kernel; the interface of
    `DSparkGQAWindowBlockAttention` over the ring (`check_cache`,
    `prepare_ring`, ``__call__``).

    Built once per deployment for ``block_rows`` (T) rows a request of
    ``num_heads`` / ``num_kv_heads`` heads of 64 over a ring of
    ``ring_tokens`` positions in ``page_tokens`` pages.
    """

    def __init__(
        self,
        device,
        max_bs: int,
        num_heads: int,
        num_kv_heads: int,
        block_rows: int,
        head_size: int,
        page_tokens: int,
        ring_tokens: int,
        kv_dtype: torch.dtype,
        softmax_scale: float,
        window: int,
    ):
        reason = flydsl_swa_config_reason(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            block_rows=block_rows,
            window=window,
            kv_dtype=kv_dtype,
            page_tokens=page_tokens,
        )
        if reason is not None:
            raise ValueError(
                f"the FlyDSL SWA draft read cannot serve this deployment: {reason}"
            )
        if ring_tokens % page_tokens:
            raise ValueError(
                f"ring of {ring_tokens} tokens is not whole {page_tokens}-token pages"
            )
        self.max_bs = max_bs
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.block_size = page_tokens
        self.ring_tokens = ring_tokens
        self.kv_dtype = kv_dtype
        self.kv_fp8 = kv_dtype.itemsize == 1
        self.softmax_scale = softmax_scale
        self.window = window
        self.T = block_rows
        # The read never quantizes q (`DSparkGQAWindowBlockAttention.casts_q`).
        self.casts_q = False
        i32 = {"dtype": torch.int32, "device": device}
        ncol = ring_table_cols(ring_tokens, window, block_rows, page_tokens)
        # Placeholders until the first `prepare_ring`: no work for any request.
        self._seq_lens = torch.zeros(max_bs, **i32)
        self._kmin = torch.zeros(max_bs, **i32)
        self._tables = torch.zeros(max_bs, ncol, **i32)
        self._qsl = torch.arange(0, (max_bs + 1) * block_rows, block_rows, **i32)
        po_n = pml_n = 0
        for reqs in (1, TPC8_MIN_REQS):
            nt, tpc = tile_config(block_rows, reqs)
            ctas = max_bs * num_kv_heads * num_splits(window, block_rows, tpc)
            po_n = max(po_n, ctas * nt * 16 * HEAD_DIM)
            pml_n = max(pml_n, ctas * 2 * nt * 16)
        self._po = torch.empty(po_n, dtype=torch.float32, device=device)
        self._pml = torch.empty(pml_n, dtype=torch.float32, device=device)
        self._warm = False

    # ---- binding ----------------------------------------------------------

    def _geometry(self, k_cache, v_cache) -> tuple[int, int, int, int]:
        """(stride_blk, stride_head, stride_slot, v_off) in bytes, or raise."""
        built = (self.block_size, self.num_kv_heads, self.head_size)
        for name, cache in (("K", k_cache), ("V", v_cache)):
            if (tuple(cache.shape[1:]), cache.dtype) != (built, self.kv_dtype):
                raise ValueError(
                    f"the FlyDSL SWA draft read was built for [pages, *{built}] in "
                    f"{self.kv_dtype}, but is bound to a {name} cache of "
                    f"{tuple(cache.shape)} in {cache.dtype}"
                )
        if k_cache.stride() != v_cache.stride() or k_cache.stride(-1) != 1:
            raise ValueError(
                f"K / V caches with strides {k_cache.stride()} / {v_cache.stride()}"
            )
        es = k_cache.element_size()
        v_off = v_cache.data_ptr() - k_cache.data_ptr()
        span = k_cache.shape[0] * k_cache.stride(0) * es
        if not 0 < v_off < (1 << 31) - span or v_off % 16:
            raise ValueError(
                f"the V plane sits {v_off} bytes from the K plane; the kernel "
                "needs it after K, 16-byte aligned, within 2 GiB"
            )
        return (
            k_cache.stride(0) * es,
            k_cache.stride(2) * es,
            k_cache.stride(1) * es,
            v_off,
        )

    def check_cache(self, k_cache, v_cache) -> None:
        """Refuse a ring the kernel cannot address, then compile before any
        CUDA-graph capture (the ring is bound after the KV allocation)."""
        self._geometry(k_cache, v_cache)
        self.warmup(k_cache, v_cache)

    def warmup(self, k_cache, v_cache) -> None:
        """Compile and run both tile configs at ``T`` rows and the combine's
        specializations on the real ring with no work (seq_len 0 / 1 key)."""
        if self._warm:
            return
        dev = k_cache.device
        sc = torch.ones(1, dtype=torch.float32, device=dev)
        for reqs in sorted({1, TPC8_MIN_REQS, min(self.max_bs, TPC8_MIN_REQS)}):
            if reqs > self.max_bs:
                continue
            q = torch.zeros(
                reqs * self.T,
                self.num_heads,
                HEAD_DIM,
                dtype=torch.bfloat16,
                device=dev,
            )
            self._seq_lens[:reqs].fill_(self.T)
            self._kmin[:reqs].zero_()
            self._tables[:reqs].zero_()
            self(q, k_cache, v_cache, sc, sc)
        self._seq_lens.zero_()
        torch.cuda.synchronize(dev)
        self._warm = True

    # ---- per step ----------------------------------------------------------

    def prepare_ring(
        self,
        row_slots,  # [bs]
        block_positions,  # [bs, T]
        avail,  # [bs]
        scheduled_bs: int,
        pages: int,
    ) -> None:
        if pages * self.block_size != self.ring_tokens:
            raise ValueError(
                f"ring of {pages} pages of {self.block_size}, built for {self.ring_tokens} tokens"
            )
        fill_ring_shifted(
            row_slots,
            block_positions,
            avail,
            scheduled_bs,
            self.window,
            self.ring_tokens,
            self.block_size,
            self._seq_lens,
            self._kmin,
            self._tables,
        )

    def prepare_ring_fused(
        self,
        row_slots,  # [bs]
        anchors,  # [bs] each request's last context position
        block_positions,  # [bs, T] out
        slots,  # [bs, T] out: the block rows' ring slots
        ctx_lens,  # [bs] out
        scheduled_bs: int,
        tags,  # [state slots, R] int32
        tag_store,  # tags' flat storage, one dump element past them
        pages: int,
    ) -> None:
        """`KimiK3DSparkGQASWA.prepare_ring_block` with this read's
        `prepare_ring` and the block positions and ctx_lens the proposer
        fills, in one launch (`dspark_fused_prep`)."""
        if (
            pages * self.block_size != self.ring_tokens
            or tags.shape[1] != self.ring_tokens
        ):
            raise ValueError(
                f"ring of {pages} pages of {self.block_size} and tags of "
                f"{tags.shape[1]}, built for {self.ring_tokens} tokens"
            )
        fill_ring_block_fused(
            row_slots,
            anchors,
            block_positions,
            slots,
            ctx_lens,
            scheduled_bs,
            tags,
            tag_store,
            self.window,
            self.block_size,
            self._seq_lens,
            self._kmin,
            self._tables,
        )

    def __call__(
        self,
        q,  # [bs * T, HQ, 64] bf16, request-major
        k_cache,  # [pages, E, HKV, 64] ring K plane
        v_cache,  # [pages, E, HKV, 64] ring V plane (after K)
        k_descale,  # [1] fp32
        v_descale,  # [1] fp32
    ) -> torch.Tensor:
        rows = q.shape[0]
        T = self.T
        bs = rows // T
        stride_blk, stride_head, stride_slot, v_off = self._geometry(k_cache, v_cache)
        if q.dtype != torch.bfloat16:
            q = q.to(torch.bfloat16)
        if q.stride(-1) != 1:
            q = q.contiguous()
        nt, tpc = tile_config(T, bs)
        n_split = num_splits(self.window, T, tpc)
        launch = _launcher(self.num_kv_heads, nt, tpc, self.window, self.kv_fp8)
        seq_lens = self._seq_lens[:bs]
        qsl = self._qsl[: bs + 1]
        tables = self._tables[:bs]
        _run_compiled(
            launch,
            q,
            k_cache.view(torch.uint8) if self.kv_fp8 else k_cache,
            tables,
            seq_lens,
            qsl,
            k_descale if self.kv_fp8 else seq_lens,
            self._kmin[:bs],
            self._po,
            self._pml,
            q.stride(0),
            q.stride(1),
            stride_blk,
            stride_head,
            stride_slot,
            v_off,
            tables.stride(0),
            self.block_size,
            float(self.softmax_scale) * LOG2E,
            n_split,
            bs,
            torch.cuda.current_stream(q.device),
        )
        out = torch.empty(
            rows, self.num_heads, HEAD_DIM, dtype=torch.bfloat16, device=q.device
        )
        _swa_gqa_combine[(bs * T, self.num_heads)](
            out,
            self._po,
            self._pml,
            qsl,
            seq_lens,
            v_descale if self.kv_fp8 else self._po,
            out.stride(0),
            out.stride(1),
            n_split,
            T,
            QG=QUERY_GROUP,
            NP=nt * 16,
            KVH=self.num_kv_heads,
            D=HEAD_DIM,
            TPC=tpc,
            W=self.window,
            S_PAD=triton.next_power_of_2(n_split),
            HAS_VSC=self.kv_fp8,
            num_warps=2,
        )
        return out
