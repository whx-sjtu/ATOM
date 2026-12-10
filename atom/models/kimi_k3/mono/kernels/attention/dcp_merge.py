# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A Kimi-K3 DSA layer's DCP8 LSE merge inside its K2 launch
(``K2Build.dcp_merge``): aiter's mailbox ``dcp_lse_combine`` (gated, row
mask, natural-log LSE) without its launch.

Sparse MLA leaves every rank the partial attention of its KV shard for all
96 heads, already through W_UV (project-before-merge): ``o`` [S, 96, 128]
bf16 and ``lse`` [S, 96] f32. Head h of rank p's twelve is p's to merge.

    push (a wave a (token, head), over every CTA's first wave first)
              this rank's rows of the 8 ranks' head h -> each owner's CMB,
              this rank's slot: tagged pairs, lanes 0 .. 31 two words each;
              the LSE pair from lanes 32 .., -inf where this rank owns no key
              of the token (``dcp_rows``: aiter's ``row_counts``)
    combine (CTAs 0 .. ``ctas(S)`` - 1, a wave a (token, own head))
              the 8 partials in rank order, LSE-weighted in fp32, times
              sigmoid(gate) -> one bf16 rounding -> the core row in ``plain``,
              then the CTA's CRDY flag
    o_proj    every o_proj CTA polls the CRDY flags before it loads the core
              (``wait_core``); its weights are in flight by then

The arithmetic is ``aiter.ops.flydsl.kernels.dcp_mailbox.combine``'s,
operation for operation, so the core rows carry the same bits.

A peer pushes layer L's CMB only past its K2 of the layer before, whose
all-reduce took every rank's o_proj partials, each loaded after that rank's
combine of the DSA layer before L had read its CMB: no push lands on pairs
still to be read, and the tag (the layer's) tells the layers apart.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import T

from atom.models.kimi_k3.mono.kernels.attention.kda import HD, NH
from atom.mono.device.ops import CM_DEV, bf2_f32, bf16_pair, rsrc, traced
from atom.mono.device.sync import publish
from atom.mono.plan.execution import BLOCKS, WAVES

TP = 8
NG = TP * NH  # 96: the DCP group's heads
VW = HD // 2  # 64 words a head row
CW = VW + 2  # CMB pairs a (source, token, head): 64 words, the LSE, a pad
LSE_AT = VW
LOG2E = 1.4426950408889634  # aiter's ``kernels_common.LOG2E``
# widest step a build takes: one token group (its combine CTAs stay within the
# first token group's AttnRes CTAs, which have one o_proj task each)
MAX_ROWS = 16
assert CW % 2 == 0  # a lane's two pairs: one 16 B store


def ctas(s: int) -> int:
    """The combine's CTAs: a wave a (token, own head), the last CTA's spare
    waves repeating the last item and storing nothing."""
    return -(-s * NH // WAVES)


assert ctas(MAX_ROWS) <= 56


def cmb_pairs(s: int) -> int:
    """The CMB region: [source rank][token][own head][CW]."""
    return TP * s * NH * CW


def cmb_pair(s, src, t, h):
    return ((src * s + t) * NH + h) * CW


def core_bytes(s: int) -> int:
    """The merged core rows in ``plain``: [token][1536] bf16."""
    return s * NH * HD * 2


@traced
def stage_push(c):
    """This rank's partials of own head h of every rank, token t -> that
    rank's CMB at this rank's slot (``cmb_pair``)."""
    s, bid, lane, wave, a = c["S"], c["bid"], c["lane"], c["wave"], c["args"]
    nr = s * NH
    nw = BLOCKS * WAVES
    ln = lane % 32
    for i in range_constexpr((nr + nw - 1) // nw):
        g = (wave + WAVES * i) * BLOCKS + bid
        if g < nr:
            t = g // NH
            h = g % NH
            ws = [
                fx.Vector(
                    bo.buffer_load(
                        rsrc(a["dcp_o"]),
                        (t * NG + p * NH + h) * VW + 2 * ln,
                        vec_width=2,
                        dtype=T.i32,
                    )
                )
                for p in range(TP)
            ]
            ls = [
                fx.Float32(
                    bo.buffer_load(
                        rsrc(a["dcp_lse"]),
                        t * NG + p * NH + h,
                        vec_width=1,
                        dtype=T.f32,
                    )
                )
                for p in range(TP)
            ]
            empty = (
                fx.Int32(
                    bo.buffer_load(rsrc(a["dcp_rows"]), t, vec_width=1, dtype=T.i32)
                )
                == 0
            )
            at = cmb_pair(s, c["rank"], t, h)
            for p in range_constexpr(TP):
                if lane < 32:
                    c["put_words"](
                        c["peer"]["cmb"][p], at + 2 * ln, [ws[p][0], ws[p][1]]
                    )
            # one lane, every owner: uniform addresses (lane-varying ones
            # take a readfirstlane loop)
            if lane == 32:
                for p in range_constexpr(TP):
                    c["put"](
                        c["peer"]["cmb"][p],
                        at + LSE_AT,
                        empty.select(fx.Float32(float("-inf")), ls[p]),
                    )


def _sigmoid(v):
    """aiter's ``_sigmoid`` (its Triton gate kernels' form)."""
    return fx.Float32(1.0) / (fx.Float32(1.0) + fx.exp2(v * fx.Float32(-LOG2E)))


@traced
def stage_combine(c):
    """CTA bid (< ``ctas(S)``), wave w: token, own head of item WAVES bid + w
    -> the merged, gated core row (lanes 0 .. 31 four values each), then the
    CTA's CRDY flag once its stores drained (``publish``). A wave past the
    last item polls the last one again and stores nothing."""
    s, bid, lane, wave, a = c["S"], c["bid"], c["lane"], c["wave"], c["args"]
    raw = bid * WAVES + wave
    item = fx.min(raw, s * NH - 1)
    t = item // NH
    h = item % NH
    ln = lane % 32
    # issued ahead of the poll, which hides its latency (as aiter's)
    gw = fx.Vector(
        bo.buffer_load(
            rsrc(a["dcp_gate"]),
            (t * a["dcp_gate_sb"] + h * HD) // 2 + 2 * ln,
            vec_width=2,
            dtype=T.i32,
        )
    )
    own = c["peer"]["cmb_own"]
    specs = [(own, cmb_pair(s, src, t, h) + LSE_AT, 1) for src in range(TP)] + [
        (own, cmb_pair(s, src, t, h) + 2 * ln, 2) for src in range(TP)
    ]
    got = c["poll"](specs, len(specs))
    ninf = fx.Float32(float("-inf"))
    lses = []
    for src in range_constexpr(TP):
        v = fx.Int32(got[src][0]).bitcast(fx.Float32)
        invalid = (v != v) | (v == fx.Float32(float("inf")))  # noqa: PLR0124
        lses.append(invalid.select(ninf, v))
    m = lses[0]
    for src in range_constexpr(1, TP):
        m = fx.max(m, lses[src])
    m = (m == ninf).select(fx.Float32(0.0), m)
    ex = [fx.exp2((lses[src] - m) * fx.Float32(LOG2E)) for src in range(TP)]
    total = ex[0]
    for src in range_constexpr(1, TP):
        total = total + ex[src]
    live = total > fx.Float32(0.0)
    inv = fx.Float32(1.0) / live.select(total, fx.Float32(1.0))
    wts = [live.select(ex[src] * inv, fx.Float32(0.0)) for src in range(TP)]
    acc = [fx.Float32(0.0)] * 4
    for src in range_constexpr(TP):
        zero = wts[src] == fx.Float32(0.0)
        for j in range_constexpr(2):
            lo, hi = bf2_f32(fx.Int32(got[TP + src][j]))
            acc[2 * j] = acc[2 * j] + zero.select(fx.Float32(0.0), lo * wts[src])
            acc[2 * j + 1] = acc[2 * j + 1] + zero.select(
                fx.Float32(0.0), hi * wts[src]
            )
    for j in range_constexpr(2):
        lo, hi = bf2_f32(fx.Int32(gw[j]))
        acc[2 * j] = acc[2 * j] * _sigmoid(lo)
        acc[2 * j + 1] = acc[2 * j + 1] * _sigmoid(hi)
    words = fx.Vector.from_elements(
        [
            bf16_pair(acc[0], acc[1]).bitcast(fx.Int32),
            bf16_pair(acc[2], acc[3]).bitcast(fx.Int32),
        ],
        fx.Int32,
    )
    if (lane < 32) & (raw < s * NH):
        bo.buffer_store(
            words,
            rsrc(c["args"]["core"]),
            (t * NH + h) * VW + 2 * ln,
            cache_modifier=CM_DEV,
        )
    publish(c["put"], c["crdy"], bid, fx.Int32(1), c["tid"] == 0)


@traced
def wait_core(c):
    """Every combine CTA's CRDY flag: the core rows are in ``plain``."""
    n = ctas(c["S"])
    if c["tid"] < n:
        c["poll"]([(c["crdy"], c["tid"], 1)])
    gpu.barrier()
