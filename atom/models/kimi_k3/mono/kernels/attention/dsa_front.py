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

``DsaFrontBuild.seam_ctas`` 14 (S <= 8: four slices' sources fit a CTA's LDS):
the seam on CTAs 0 .. 13, four of K1's 128-column slices each, so every task
has its own GEMV CTA (14 ..) streaming from kernel start -- a CU streams ~20
GB/s, so tasks left for after the seam end ~10 us past the rest. The same
seam arithmetic slice by slice (``seam_multi``), the same sums.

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
    GSL,
    HIDDEN,
    LDS_PAD,
    NA,
    QC,
    attnres,
    bf4_words,
    bf16r,
    f32_of,
    ld_bf4,
    stage_gate,
    stage_slice,
    sum_polled,
)
from atom.models.kimi_k3.mono.sources import SOURCES
from atom.mono.device import gemv
from atom.mono.device.ops import (
    CM_DEV,
    CM_NT,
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
from atom.mono.device.stamps import stamp, stamp_begin, stamp_flush
from atom.mono.device.sync import Mailbox, publish, sreg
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
LDS_LIMIT = 163840  # gfx950's LDS a workgroup
SEAM14_ROWS = 8  # the 14-CTA seam's rows at most (four slices' sources in LDS)
# timeline points: start, slice, gate, mix (x out), x staged, gemv done, late
# done, norm done
TL_POINTS = 8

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
    # the seam's CTAs: 56 (a slice each) or 14 (four each; S <= 8)
    seam_ctas: int = field(default=NA, metadata={"sym": "na"})
    # per-CTA phase stamps (``TL_POINTS``) -> ``tl`` [CTA][points] int64
    timeline: bool = field(default=False, metadata={"sym": "t"})
    # <= 8 rows: the first ``w_split`` of a wave's 7 weight chunks issued
    # before the x wait, the rest after x's loads (0: all before, x staged
    # behind every one of them). The same operands into the same MFMAs
    w_split: int = field(default=0, metadata={"sym": "ws"})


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
        "tl",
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
    per, nch = gemv.chunks(HIDDEN)
    r_w, cm = rsrc(a["w"]), 0 if c["w_cached"] else CM_NT

    def chunk(i):  # ``gemv.loads``' chunk i
        k0 = fx.min(wave + WAVES * i, nch - 1) * gemv.KCH
        return gemv.chunk_ops(r_w, task * ROWS, HIDDEN, k0, lane, False, cm)

    ws = c["w_split"] if s <= XT else 0
    ops = [chunk(i) for i in range(ws or per)]
    wait_x(c)
    if const_expr(ws):
        # x into registers, then the rest of the weights, then x into LDS: its
        # stores wait for x alone (vmcnt counts in order), the weights stream on
        xs = gemv.rows_loads(tid, c["xbuf"], s, HIDDEN, HIDDEN)
        ops += [chunk(i) for i in range(ws, per)]
        gemv.rows_store(tid, xs, s, HIDDEN, c["xl"], XROW)
        gpu.barrier()
    for t0 in range_constexpr(0, s, XT):
        n = min(XT, s - t0)
        if const_expr(not ws):
            gemv.rows_to_lds(
                tid,
                c["xbuf"] + fx.Int64(t0 * HIDDEN * 2),
                HIDDEN,
                n,
                c["xl"],
                XROW,
                CM_DEV,
            )
        if const_expr(t0 == 0):
            c["stamp"](4)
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
    c["stamp"](5)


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


# ---------------------------------------------------------------- seam (14 CTAs)
@traced
def mix_multi(c, tasks, words):
    """K1's ``stage_mix`` for this CTA's slices ``tasks`` (their sources at
    ``vals`` + k ``words``): every slice's mix and MSQ partial first, then the
    one MSQ wait, then x and XRDY a slice -- K1's arithmetic in K1's order."""
    s, ns, tid, lane, red = c["S"], c["NS"], c["tid"], c["lane"], c["red"]
    a = c["args"]
    nw = s * (ns + 1)
    if tid < nw:
        v = c["poll"]([(c["wgt"], tid, 1)])[0][0]
        fx.ptr_store(f32_of(v), red + tid)
    gpu.barrier()
    mine = tid < s * QC
    t = fx.min(tid // QC, s - 1)
    cc = (tid % QC) * 4
    mixes = []
    for k, task in enumerate(tasks):
        mixed = []
        for j in range_constexpr(4):
            acc = fx.Float32(0.0)
            for src in range_constexpr(ns):
                acc = acc + fx.ptr_load(red + (t * (ns + 1) + src)) * fx.ptr_load(
                    c["vals"] + (k * words + (t * ns + src) * COLS + cc + j)
                )
            mixed.append(acc / fx.ptr_load(red + (t * (ns + 1) + ns)))
        sq = (
            mixed[0] * mixed[0]
            + mixed[1] * mixed[1]
            + mixed[2] * mixed[2]
            + mixed[3] * mixed[3]
        )
        sq = butterfly(sq, (16, 8, 4, 2, 1))
        if mine & (lane % 32 == 0):
            c["put"](c["msq"], task * s + t, sq)
        mixes.append(mixed)
    gpu.barrier()
    if tid < 8 * s:
        g = tid // s
        tt = tid % s
        vals = c["poll"]([(c["msq"], (g * GSL + k) * s + tt, 1) for k in range(GSL)])
        fx.ptr_store(sum_polled(vals), red + (128 + g * s + tt))
    gpu.barrier()
    tot = fx.ptr_load(red + (128 + t))
    for g in range_constexpr(1, 8):
        tot = tot + fx.ptr_load(red + (128 + g * s + t))
    r = hw_rsq(tot * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["out_eps"]))
    for k, task in enumerate(tasks):
        c0 = task * COLS
        wn = ld_bf4(a["in_nw"], c0 + cc)
        xw = bf4_words([mixes[k][j] * r * wn[j] for j in range(4)])
        if mine:
            at = (t * HIDDEN + c0 + cc) // 2
            bo.buffer_store(xw, rsrc(c["xbuf"]), at, cache_modifier=CM_DEV)
    for task in tasks:
        publish(c["put"], c["xrdy"], task, fx.Int32(1), tid == 0)


@traced
def seam_multi(c, bid, na, on, tls):
    """The seam on CTA ``bid`` of ``na``: slices bid, bid + na, .. (each its
    own ``vals``), token bid's gate, then ``mix_multi``."""
    s, ns = c["S"], c["NS"]
    words = s * ns * COLS
    tasks = [bid + na * k for k in range(NA // na)]
    enter_stage("k1.slice")
    for k, task in enumerate(tasks):
        stage_slice({**c, "vals": c["vals"] + k * words}, task)
    stamp(on, tls, c["tid"], 1)
    enter_stage("k1.gate")
    if bid < s:
        stage_gate(c, bid)
    stamp(on, tls, c["tid"], 2)
    enter_stage("k1.mix")
    mix_multi(c, tasks, words)
    stamp(on, tls, c["tid"], 3)


# ---------------------------------------------------------------- kernel
_BUILDS: dict = {}


def build(key: DsaFrontBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    s, ns = key.tokens, key.nblocks + 1
    na = key.seam_ctas
    spc = NA // na  # slices a seam CTA
    late = max(TASKS - (BLOCKS - na), 0)  # tasks for the seam CTAs after it
    norm0 = NORM0 if late else 0
    assert 1 <= s <= MAX_S and 1 <= key.nblocks and na in (NA, NA // 4)
    assert late <= norm0 or not late and s <= na
    assert spc * s * ns * COLS * 4 + WAVES * 64 * 4 * 4 + 64 <= LDS_LIMIT, (s, ns)
    assert spc == 1 or key.late_attn, "seam_ctas 14: no late tasks to place"
    lay = scratch_layout(key)
    on = key.timeline

    @fx.struct
    class AttnLds:
        vals: fx.Array[fx.Float32, spc * s * ns * COLS, 16]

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
        tls: fx.Array[fx.Int64, TL_POINTS, 16]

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
        tl: Int64,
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
            "w_split": key.w_split,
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
        tls = lds.tls.ptr
        c["stamp"] = lambda k: stamp(on, tls, tid, k)
        stamp_begin(on, tls, tid, TL_POINTS)
        if bid < na:
            if const_expr(spc == 1):
                attnres(c, bid, s, on, tls)
            else:
                seam_multi(c, bid, na, on, tls)
            if const_expr(late and key.late_attn):  # noqa: SIM102
                if bid < late:
                    enter_stage("d1a.late")
                    gemv_task(c, BLOCKS - na + bid)
            stamp(on, tls, tid, 6)
            enter_stage("d1a.norm")
            if (bid >= norm0) & (bid < norm0 + s):
                stage_norm(c, bid - norm0)
            stamp(on, tls, tid, 7)
        else:
            if bid < na + TASKS:
                enter_stage("d1a.gemv")
                gemv_task(c, bid - na)
            if const_expr(late and not key.late_attn):  # noqa: SIM102
                if bid < na + late:
                    gemv_task(c, bid - na + BLOCKS - na)
            stamp(on, tls, tid, 6)
        stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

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
        tl: Int64,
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
            tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(dsa_front, launch)
    _BUILDS[key] = launch
    return launch
