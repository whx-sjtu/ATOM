# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# The stage layout follows vLLM's D1a (vllm-project/vllm @ 020490af,
# vllm/models/kimi_k3/amd/specialized_decode/mono/attention/dsa_pre.py:
# ``gemv_tasks`` / ``stage_proj`` / ``stage_norm`` / ``block_sum2``), itself
# built on ATOM's K1 stages; here on ATOM's K1 AttnRes stages and atom.mono.
"""D1a front ``dsa_front`` (``ATOM_MONO_DSA_FRONT``): a Kimi-K3.1 DSA layer
from the AttnRes seam to the inputs of its indexer and MLA, for a step of S <=
16 rows at TP8 + DCP8. One launch in place of three (the seam's Triton
AttnRes, the merged ``[fused_qkv_a | g_proj]`` BF16 GEMM, aiter's
``fused_qk_rmsnorm``); what follows (the mono indexer, q_b, the qtail, the
MLA) reads the same tensors as before.

``BLOCKS`` CTAs x ``THREADS`` threads, no cross-rank traffic:

    attn CTAs 0 .. 55   K1's AttnRes seam (``kda.attnres``): prefix + delta
                        stored back, the softmax mix, input_layernorm -> bf16
                        x rows (plain), an XRDY flag a slice
    gemv CTAs 56 ..     the merged weight's 16-row task bid - 56, its weights
                        issued at kernel start (the first 200 of 238 tasks);
                        attn CTAs 0 .. 37 take tasks 200 .. 237 (g_proj rows)
                        once their seam is done. A task's rows of every token
                        -> ``out`` [S, 3808] bf16; q_c / kv_c rows also -> QA
                        (tagged bf16 pairs)
    norm (token t on attn CTA 40 + t)
                        q_a / kv_a RMSNorm of the token's QA row -> ``q_out``
                        [S, 1536], ``kv_out`` [S, 512] bf16

Rounding: the seam is K1's; every GEMV output is bf16(fp32 sum) as the GEMM's,
the sums in another order (BF16 linear, the SA precision policy's); the norm is
aiter's formula, ``(x rsq(ss / n + eps)) w`` rounded once to bf16.
"""

from dataclasses import dataclass, field

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64

from atom.models.kimi_k3.mono.config import DSA_FRONT_SPLIT, DSA_G_ROWS
from atom.models.kimi_k3.mono.kernels.attention.kda import (
    COLS,
    HIDDEN,
    LDS_PAD,
    NA,
    attnres,
    bf4_words,
    bf16r,
    ld_bf4,
)
from atom.models.kimi_k3.mono.sources import SOURCES
from atom.mono.device import gemv
from atom.mono.device.ops import (
    CM_DEV,
    bf16_pair,
    bf_hi,
    bf_lo,
    butterfly,
    div_rn,
    hw_rsq,
    kernel_symbol,
    row_sum,
    rsrc,
    traced,
)
from atom.mono.device.sync import Mailbox, sreg
from atom.mono.plan.build_key import key_tuple, symbol_params
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES
from atom.mono.plan.layout import pair_layout
from atom.mono.plan.trace import enter_stage
from atom.mono.runtime.abi import KernelAbi

# q_lora, kv_lora, rope, the indexer key (wk) and head weights (weights_proj)
QL, KVL, ROPE, IKD, IVN = DSA_FRONT_SPLIT
A_ROWS = sum(DSA_FRONT_SPLIT)  # 2272: fused_qkv_a's rows
W_ROWS = A_ROWS + DSA_G_ROWS  # 3808: ``_QkvgMerge.weight``
ROWS = gemv.ROWS
TASKS = W_ROWS // ROWS  # 238
QA = QL + KVL  # 2048: a token's rows the norm reads
QA_TASKS = QA // ROWS  # 128
GEMV_CTAS = BLOCKS - NA  # 200
LATE = TASKS - GEMV_CTAS  # 38: tasks on attn CTAs, after their seam
NORM0 = 40  # token t's norm on attn CTA NORM0 + t (past the late tasks' CTAs)
MAX_S = 16
XT = 8  # x rows staged a tile (16 padded 7168-wide rows exceed LDS)
XROW = HIDDEN + LDS_PAD

assert W_ROWS % ROWS == 0 and 0 < LATE <= NORM0 and NORM0 + MAX_S <= NA
# the late tasks are g_proj's (no in-launch reader); the norm reads tasks < 128
assert GEMV_CTAS >= QA_TASKS and GEMV_CTAS >= A_ROWS // ROWS
assert QL // 4 == 6 * 64 and KVL // 4 == 2 * 64 and THREADS == 8 * 64

_STREAM = fx.Stream(None)


@dataclass(frozen=True)
class DsaFrontBuild:
    tokens: int = field(metadata={"sym": "s"})  # S
    nblocks: int = field(metadata={"sym": "nb"})  # AttnRes block sources
    eps: float = 1e-5  # AttnRes norm
    out_eps: float = 1e-5  # input_layernorm
    q_eps: float = 1e-5  # q_a_layernorm
    kv_eps: float = 1e-5  # kv_a_layernorm
    # the weight loads cached (whole lines from L2), not nontemporal: K1's
    # pick at one x slab (``kda.w_line_at``)
    w_cached: bool = field(default=True, metadata={"sym": "wc"})
    # tasks 200 .. 237 on the attn CTAs once their seam is done (else, as
    # vLLM's D1a, a second task on GEMV CTAs 56 .. 93 after their first)
    late_attn: bool = field(default=True, metadata={"sym": "la"})


def symbol(key: DsaFrontBuild) -> str:
    return kernel_symbol("k3_mono_dsa_front", **symbol_params(key))


ABI = KernelAbi(
    (
        "prefix",
        "delta",
        "blocks",
        "blk_sm",
        "blk_sr",
        "ares_nw",
        "ares_qk",
        "in_nw",
        "w",
        "q_nw",
        "kv_nw",
        "out",
        "q_out",
        "kv_out",
        "scratch",
        "plain",
        "layer",
    )
)


def scratch_layout(key: DsaFrontBuild) -> dict:
    s, ns = key.tokens, key.nblocks + 1
    return pair_layout(
        (
            ("part", NA * s * ns * 2),
            ("wgt", s * (ns + 1)),
            ("msq", NA * s),
            ("xrdy", NA),
            ("qa", s * QA // 2),  # bf16 pairs
        )
    )


def scratch_bytes(key: DsaFrontBuild) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


def plain_layout(key: DsaFrontBuild) -> dict:
    """The bf16 x rows, as K1's (never in the scratch: see ``kda.plain_layout``)."""
    return {"x": (0, key.tokens * HIDDEN * 2)}


def plain_bytes(key: DsaFrontBuild) -> int:
    return max(o + n for o, n in plain_layout(key).values())


# ---------------------------------------------------------------- gemv
@traced
def wait_x(c):
    """Every slice's x rows stored (XRDY)."""
    if c["tid"] < NA:
        c["poll"]([(c["xrdy"], c["tid"], 1)])
    gpu.barrier()


@traced
def gemv_task(c, task):
    """Rows 16 task .. of the merged weight against every token's x: its
    weights issued first (in registers), then x a tile of ``XT`` rows at a
    time into LDS. bf16 sums -> ``out``; q_c / kv_c rows also -> QA."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    ops = gemv.loads(lane, wave, a["w"], task * ROWS, HIDDEN, nt=not c["w_cached"])
    wait_x(c)
    for t0 in range_constexpr(0, s, XT):
        n = min(XT, s - t0)
        gemv.rows_to_lds(
            tid, c["xbuf"] + fx.Int64(t0 * HIDDEN * 2), HIDDEN, n, c["xl"], XROW, CM_DEV
        )
        acc = gemv.mfmas(lane, wave, c["xl"], XROW, HIDDEN, n, ops)
        fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
        gpu.barrier()
        r2 = tid % (ROWS // 2)
        tt = fx.min(tid // (ROWS // 2), n - 1)
        live = tid < (ROWS // 2) * n
        v0 = bf16r(row_sum(red, 2 * r2, tt))
        v1 = bf16r(row_sum(red, 2 * r2 + 1, tt))
        t = t0 + tt
        col = task * ROWS + 2 * r2
        if live:
            bo.buffer_store(bf16_pair(v0, v1), rsrc(a["out"]), (t * W_ROWS + col) // 2)
        if live & (task < QA_TASKS):
            c["put_bf"](c["qa"], t * QA + col, [v0, v1])
        gpu.barrier()


# ---------------------------------------------------------------- norm
@traced
def block_sum2(c, v):
    """Waves 0 .. 5's sum and waves 6, 7's sum of ``v`` (the q / kv threads)."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    v = butterfly(v, (32, 16, 8, 4, 2, 1))
    gpu.barrier()
    if lane == 0:
        fx.ptr_store(v, red + wave)
    gpu.barrier()
    q = fx.ptr_load(red + 0)
    for w in range_constexpr(1, 6):
        q = q + fx.ptr_load(red + w)
    kv = fx.ptr_load(red + 6) + fx.ptr_load(red + 7)
    return q, kv


@traced
def stage_norm(c, t):
    """Token t: q_c (threads 0 .. 383, 4 columns each) and kv_c (384 ..)
    RMSNorm -> ``q_out`` / ``kv_out`` bf16."""
    tid, a = c["tid"], c["args"]
    is_q = tid < QL // 4
    col = is_q.select(tid * 4, QL + (tid - QL // 4) * 4)
    w = c["poll"]([(c["qa"], (t * QA + col) // 2, 2)])[0]
    v = [bf_lo(w[0]), bf_hi(w[0]), bf_lo(w[1]), bf_hi(w[1])]
    sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
    qs, kvs = block_sum2(c, sq)
    # aiter's rsqrtf(ss / n + eps), the division rounded as IEEE's
    rq = hw_rsq(
        div_rn(qs, fx.Float32(QL), fx.Float32(1.0 / QL)) + fx.Float32(c["q_eps"])
    )
    rkv = hw_rsq(
        div_rn(kvs, fx.Float32(KVL), fx.Float32(1.0 / KVL)) + fx.Float32(c["kv_eps"])
    )
    nw = ld_bf4(a["q_nw"], fx.min(tid, QL // 4 - 1) * 4)
    kw = ld_bf4(a["kv_nw"], fx.max(tid - QL // 4, 0) * 4)
    r = is_q.select(rq, rkv)
    y = [(v[j] * r) * is_q.select(nw[j], kw[j]) for j in range(4)]
    if is_q:
        bo.buffer_store(bf4_words(y), rsrc(a["q_out"]), (t * QL + tid * 4) // 2)
    if tid >= QL // 4:
        at = (t * KVL + (tid - QL // 4) * 4) // 2
        bo.buffer_store(bf4_words(y), rsrc(a["kv_out"]), at)
    gpu.barrier()


# ---------------------------------------------------------------- kernel
_BUILDS: dict = {}


def build(key: DsaFrontBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    s, ns = key.tokens, key.nblocks + 1
    assert 1 <= s <= MAX_S and 1 <= key.nblocks
    lay = scratch_layout(key)

    @fx.struct
    class AttnLds:
        vals: fx.Array[fx.Float32, s * ns * COLS, 16]

    @fx.struct
    class GemvLds:
        xl: fx.Array[fx.Int32, min(s, XT) * XROW // 2, 16]

    @fx.union
    class RoleLds:
        attn: AttnLds
        gemv: GemvLds

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]

    keyed = key_tuple(key, SOURCES)
    name = symbol(key)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def dsa_front(
        prefix: Int64,
        delta: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w: Int64,
        q_nw: Int64,
        kv_nw: Int64,
        out: Int64,
        q_out: Int64,
        kv_out: Int64,
        scratch: Int64,
        plain: Int64,
        layer: Int32,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Smem).peek()
        role = alloc.allocate(RoleLds)
        al, gl = role.attn.peek(), role.gemv.peek()
        # ``layer``: the DSA layer's id, a K1 slot no KDA layer takes; the step's
        # scratch is zeroed before its first kernel (``StepMailboxes``)
        mb = Mailbox(layer)
        c = {
            "S": s,
            "NS": ns,
            "NB": key.nblocks,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "delta": True,
            "debug": False,
            "eps": key.eps,
            "out_eps": key.out_eps,
            "q_eps": key.q_eps,
            "kv_eps": key.kv_eps,
            "w_cached": key.w_cached,
            "put": mb.put,
            "put_bf": mb.put_bf,
            "poll": mb.poll,
            "red": lds.red.ptr,
            "vals": al.vals.ptr,
            "xl": gl.xl.ptr,
            "xbuf": plain + fx.Int64(plain_layout(key)["x"][0]),
            "args": {
                "prefix": prefix,
                "delta": delta,
                "blocks": blocks,
                "blk_sm": blk_sm,
                "blk_sr": blk_sr,
                "ares_nw": ares_nw,
                "ares_qk": ares_qk,
                "in_nw": in_nw,
                "x_dbg": 0,
                "w": w,
                "q_nw": q_nw,
                "kv_nw": kv_nw,
                "out": out,
                "q_out": q_out,
                "kv_out": kv_out,
            },
        }
        for region in lay:
            c[region] = sreg(scratch, lay[region][0], region)
        if bid < NA:
            attnres(c, bid, s, False, None)
            if const_expr(key.late_attn):  # noqa: SIM102
                if bid < LATE:
                    enter_stage("d1a.late")
                    gemv_task(c, GEMV_CTAS + bid)
            enter_stage("d1a.norm")
            if (bid >= NORM0) & (bid < NORM0 + s):
                stage_norm(c, bid - NORM0)
        else:
            enter_stage("d1a.gemv")
            gemv_task(c, bid - NA)
            if const_expr(not key.late_attn):  # noqa: SIM102
                if bid < NA + LATE:
                    gemv_task(c, bid - NA + GEMV_CTAS)

    @flyc.jit
    def launch(
        prefix: Int64,
        delta: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w: Int64,
        q_nw: Int64,
        kv_nw: Int64,
        out: Int64,
        q_out: Int64,
        kv_out: Int64,
        scratch: Int64,
        plain: Int64,
        layer: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        dsa_front(
            prefix,
            delta,
            blocks,
            blk_sm,
            blk_sr,
            ares_nw,
            ares_qk,
            in_nw,
            w,
            q_nw,
            kv_nw,
            out,
            q_out,
            kv_out,
            scratch,
            plain,
            layer,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(dsa_front, launch)
    _BUILDS[key] = launch
    return launch
