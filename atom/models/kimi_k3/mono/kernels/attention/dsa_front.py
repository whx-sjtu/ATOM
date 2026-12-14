# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# The stage layout follows vLLM's D1a (vllm-project/vllm @ 020490af,
# vllm/models/kimi_k3/amd/specialized_decode/mono/attention/dsa_pre.py:
# ``gemv_tasks`` / ``stage_proj`` / ``stage_norm`` / ``block_sum2``), itself
# built on ATOM's K1 stages; here on ATOM's K1 AttnRes stages and atom.mono.
"""D1a front ``dsa_front`` (``ATOM_MONO_DSA_FRONT``): a Kimi-K3.1 DSA layer
from the AttnRes seam to the inputs of its indexer and MLA, for a step of S <=
8 rows at TP8 + DCP8. One launch in place of three (the seam's Triton AttnRes,
the merged ``[fused_qkv_a | g_proj]`` BF16 GEMM, aiter's ``fused_qk_rmsnorm``);
what follows (the mono indexer, q_b, the qtail, the MLA) reads the same
tensors as before.

``BLOCKS`` CTAs x ``THREADS`` threads, no cross-rank traffic:

    attn CTAs 0 .. 55   K1's AttnRes seam (``kda.attnres``): prefix + delta
                        stored back, the softmax mix, input_layernorm -> bf16
                        x rows (plain), an XRDY flag a slice
    gemv CTAs 56 ..     main task bid - 56 (tasks 0 .. 199: 16 rows, all of K)
                        and piece bid - 56 of the late tasks 200 .. 237 (a
                        piece: one 1024-column K group, a chunk a wave), both
                        issued at kernel start. Main rows -> ``out`` [S, 3808]
                        bf16 (q_c / kv_c rows also -> QA, tagged bf16 pairs);
                        the piece -> its fp32 partial (LP)
    attn CTAs, past the seam
                        pieces 200 + bid (and 256 + bid) on their K group's x
                        columns; then late task bid (< 38): its 7 partials
                        summed in K order -> ``out``
    norm (token t on attn CTA 40 + t)
                        q_a / kv_a RMSNorm of the token's QA row -> ``q_out``
                        [S, 1536], ``kv_out`` [S, 512] bf16

A CU streams ~20-30 GB/s, so a whole task left for the seam CTAs ended ~5 us
past the rest (GPU check mb-r2front2: timeline 20.1 vs 15.2 us); a piece is
1/7 of one. Rounding: the seam is K1's; every GEMV output is bf16(fp32 sum) as
the GEMM's, the sums in another order (a late row: its K groups' sums, then
their sum; BF16 linear, the SA precision policy's); the norm is aiter's
formula, ``(x rsq(ss / n + eps)) w`` rounded once to bf16.
"""

from dataclasses import dataclass, field

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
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
    f32_of,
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
    mfma_bf16,
    row_sum,
    rsrc,
    traced,
)
from atom.mono.device.stamps import stamp, stamp_begin, stamp_flush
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
MAIN = BLOCKS - NA  # 200: tasks a GEMV CTA streams whole
LATE = TASKS - MAIN  # 38: tasks streamed as pieces
KG = gemv.KGROUP  # 1024: a piece's K columns (a chunk a wave)
NKG = HIDDEN // KG  # 7: a task's pieces
PIECES = LATE * NKG  # 266: 200 on the GEMV CTAs, 66 on the attn CTAs
NORM0 = 40  # token t's norm on attn CTA NORM0 + t
MAX_S = 8  # x rows in LDS at once (16 padded 7168-wide rows exceed it)
XROW = HIDDEN + LDS_PAD
KROW = KG + LDS_PAD  # an attn CTA's x row: its piece's K group only
# timeline points: start, slice, gate, mix (x out), x staged, main done,
# pieces done, end
TL_POINTS = 8

assert W_ROWS % ROWS == 0 and gemv.chunks(HIDDEN)[0] == NKG
assert MAIN >= QA_TASKS and MAIN >= A_ROWS // ROWS  # the late tasks are g_proj's
assert MAIN <= PIECES <= MAIN + 2 * NA and LATE <= NORM0 and NORM0 + MAX_S <= NA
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
    # per-CTA phase stamps (``TL_POINTS``) -> ``tl`` [CTA][points] int64
    timeline: bool = field(default=False, metadata={"sym": "t"})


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
            ("lp", PIECES * ROWS * s),  # fp32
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


def chunk(c, task, i):
    """This wave's chunk i of rows 16 task ..: ``gemv.loads``' entry i (K
    columns (wave + 8 i) 128 ..), loaded whole lines from L2 (K1's pick at
    one x slab, ``kda.w_line_at``; NT measured 0.5-1.4 us a layer slower)."""
    k0 = (c["wave"] + WAVES * i) * gemv.KCH
    r_w = rsrc(c["args"]["w"])
    return gemv.chunk_ops(r_w, task * ROWS, HIDDEN, k0, c["lane"], False, 0)


@traced
def mfma_chunk(c, op, kk0, xrow, acc):
    """One chunk's MFMAs (``gemv.mfmas``' inner loop): ``op`` against the LDS x
    rows (``xrow`` bf16 apart) at columns kk0 + (lane / 16) 8 + 32 q."""
    lane, s = c["lane"], c["S"]
    t = fx.min(lane % ROWS, s - 1)
    for q in range_constexpr(4):
        at = (t * xrow + kk0 + (lane // ROWS) * 8 + 32 * q) // 2
        xb = fx.Vector(
            fx.ptr_load(c["xl"] + at, result_type=fx.Vector.make_type(4, fx.Int32))
        )
        acc = mfma_bf16(op[q].bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc)
    return acc


@traced
def put_partial(c, piece, acc):
    """A piece's waves' accumulators summed in wave order -> its LP partial."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if tid < ROWS * s:
        r = tid % ROWS
        t = tid // ROWS
        c["put"](c["lp"], (piece * ROWS + r) * s + t, row_sum(red, r, t))
    gpu.barrier()


@traced
def gemv_cta(c, task):
    """Main task ``task`` and piece ``task``, both issued first: bf16 sums ->
    ``out`` (q_c / kv_c rows also -> QA), the piece's partial -> LP."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    ops = [chunk(c, task, i) for i in range(NKG)]
    pkg = task % NKG
    op_p = chunk(c, MAIN + task // NKG, pkg)
    wait_x(c)
    gemv.rows_to_lds(tid, c["xbuf"], HIDDEN, s, c["xl"], XROW, CM_DEV)
    c["stamp"](4)
    acc = gemv.mfmas(lane, wave, c["xl"], XROW, HIDDEN, s, ops)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    r2 = tid % (ROWS // 2)
    t = fx.min(tid // (ROWS // 2), s - 1)
    live = tid < (ROWS // 2) * s
    v0 = bf16r(row_sum(red, 2 * r2, t))
    v1 = bf16r(row_sum(red, 2 * r2 + 1, t))
    col = task * ROWS + 2 * r2
    if live:
        bo.buffer_store(bf16_pair(v0, v1), rsrc(a["out"]), (t * W_ROWS + col) // 2)
    if live & (task < QA_TASKS):
        c["put_bf"](c["qa"], t * QA + col, [v0, v1])
    gpu.barrier()
    c["stamp"](5)
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    kk0 = (wave + WAVES * pkg) * gemv.KCH
    put_partial(c, task, mfma_chunk(c, op_p, kk0, XROW, zero))


@traced
def attn_pieces(c, bid):
    """Attn CTA ``bid``'s pieces past its seam: MAIN + bid, MAIN + NA + bid
    (< PIECES), weights issued together, each on its K group's x columns."""
    s, tid, wave = c["S"], c["tid"], c["wave"]
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    pieces = [MAIN + bid + NA * m for m in range(-(-(PIECES - MAIN) // NA))]
    # a piece past the last loads the last one's rows (never multiplied)
    ops = [chunk(c, fx.min(p, PIECES - 1) // NKG + MAIN, p % NKG) for p in pieces]
    wait_x(c)
    for m in range_constexpr(len(pieces)):
        p = pieces[m]
        if p < PIECES:
            gemv.rows_to_lds(
                tid, c["xbuf"], KG, s, c["xl"], KROW, CM_DEV, HIDDEN, p % NKG * KG
            )
            put_partial(c, p, mfma_chunk(c, ops[m], wave * gemv.KCH, KROW, zero))


@traced
def late_reduce(c, j):
    """Late task j's 7 partials (LP) summed in K order -> its ``out`` rows."""
    s, tid = c["S"], c["tid"]
    if tid < (ROWS // 2) * s:
        r2 = tid % (ROWS // 2)
        t = tid // (ROWS // 2)
        specs = [
            (c["lp"], ((j * NKG + kg) * ROWS + 2 * r2 + h) * s + t, 1)
            for h in range(2)
            for kg in range(NKG)
        ]
        got = c["poll"](specs)
        v = []
        for h in range_constexpr(2):
            acc = f32_of(got[h * NKG][0])
            for kg in range_constexpr(1, NKG):
                acc = acc + f32_of(got[h * NKG + kg][0])
            v.append(acc)
        col = (MAIN + j) * ROWS + 2 * r2
        bo.buffer_store(
            bf16_pair(v[0], v[1]), rsrc(c["args"]["out"]), (t * W_ROWS + col) // 2
        )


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
    on = key.timeline

    @fx.struct
    class AttnLds:
        vals: fx.Array[fx.Float32, s * ns * COLS, 16]

    @fx.struct
    class GemvLds:
        xl: fx.Array[fx.Int32, s * XROW // 2, 16]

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
        tls = lds.tls.ptr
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
            "put": mb.put,
            "put_bf": mb.put_bf,
            "poll": mb.poll,
            "red": lds.red.ptr,
            "vals": al.vals.ptr,
            "xl": gl.xl.ptr,
            "xbuf": plain + fx.Int64(plain_layout(key)["x"][0]),
            "stamp": lambda k: stamp(on, tls, tid, k),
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
        stamp_begin(on, tls, tid, TL_POINTS)
        if bid < NA:
            attnres(c, bid, s, on, tls)
            enter_stage("d1a.pieces")
            attn_pieces(c, bid)
            stamp(on, tls, tid, 6)
            enter_stage("d1a.late")
            if bid < LATE:
                late_reduce(c, bid)
            enter_stage("d1a.norm")
            if (bid >= NORM0) & (bid < NORM0 + s):
                stage_norm(c, bid - NORM0)
            stamp(on, tls, tid, 7)
        else:
            enter_stage("d1a.gemv")
            gemv_cta(c, bid - NA)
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
