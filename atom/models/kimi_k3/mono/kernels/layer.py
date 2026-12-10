# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from vLLM PR #60683, vllm/models/kimi_k3/amd/mono/layer.py, whose own device layer was a
# fork of ATOM's atom/mono (MIT, Copyright (C) 2026, Advanced Micro
# Devices, Inc.). This port reads those primitives from atom.mono
# directly and takes ATOM's mailbox discipline in place of the fork's.
"""K2 ``layer_post``: one Kimi-K3 layer from the attention's core output (the
o_proj input) to the layer's MoE output, in one launch -- K2a's o_proj, its
all-reduce and the MLP AttnRes seam, then K2b's latent MoE (``moe``).

As ATOM's ``layer_post``, the two halves share the launch so that the MoE's
static weights stream while the AttnRes chain (partials -> reduce -> slice ->
gate -> mix) is still settling: the CTAs that will run the router, latent and
shared gate/up GEMVs issue their weights before they first wait.

    every CTA        o_proj (448 x 16 rows) -> partials to their columns'
                     owner rank (``OWN_COLS``): two tasks on CTAs 56 .. 247,
                     one on the rest (``o_slot``)
    CTAs 0 .. 55     K2a's reduce + AttnRes (slice, gate, mix -> x rows + XRDY)
                     of the first token group; then route (tokens bid, + 56 ..)
    CTAs 56 g ..     past 16 rows, token group g's AttnRes (g >= 1), after
                     their o_proj
    CTAs 56 .. 151   the shared gate/up (96 tasks, weights right after o_proj)
    CTAs 160 .. 243  router parts (28) and latent parts (56): weights first
                     (``group0_first`` at three groups: 168 .. 251, past
                     the AttnRes CTAs)
    every CTA        ug (the first round placed, the rest from a queue); then
                     down (0 .. 223), or the shared SiTU and down (224 .. 255);
                     lnorm (56 .. 83), up (0 .. 55), reduce (200 .. 255)
"""

from dataclasses import dataclass, field, fields

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Int32, Int64

from atom.models.kimi_k3.mono.kernels.attention import back as k2a
from atom.models.kimi_k3.mono.kernels.attention import dcp_merge as dm
from atom.models.kimi_k3.mono.kernels.attention.kda import (
    _SOURCES,
    COLS,
    HIDDEN,
    NA,
    TG,
    groups,
    slice_compute,
    slice_loads,
    stage_gate,
    stage_mix,
)
from atom.models.kimi_k3.mono.kernels.stages import moe as k2b
from atom.mono.device import gemv
from atom.mono.device.ops import CM_DEV, kernel_symbol, load_ptr64, traced
from atom.mono.device.ranks import peer_bases
from atom.mono.device.stamps import stamp, stamp_begin, stamp_flush
from atom.mono.device.sync import Mailbox, preg, sreg
from atom.mono.plan.build_key import key_tuple, symbol_params
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES
from atom.mono.plan.layout import byte_layout, pair_layout
from atom.mono.plan.trace import enter_stage
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.debug import region_ids

O0 = NA  # the CTAs past AttnRes's: o_proj's first round, then the early GEMVs
OTASKS = k2a.OTASKS  # 448
O_ROUNDS = (OTASKS + BLOCKS - 1) // BLOCKS  # 2: every CTA takes o_proj tasks


def o_slot(bid):
    """CTA bid's first o_proj task: CTAs O0 .. take 0 .., the AttnRes CTAs the
    last 56 slots, whose second task is past OTASKS (one task each: their
    reduce waits on the slowest partial)."""
    return (bid + BLOCKS - O0) % BLOCKS


E0 = 160  # router / latent CTAs (their weights in flight under their o_proj)
# ``group0_first`` at three groups: past the AttnRes CTAs (56 g ..), so no
# router task waits behind group 2's AttnRes
E0_PAST = 3 * NA
# timeline points: 0 start, 1 o_proj done / AR reduced, 2 early done / slice,
# 3 ug, 4 down/sdown, 5 lnorm, 6 up, 7 reduce, 8 gate, 9 mix (x published),
# 10 route, 11 route table, 12 latent quant, 13 route starts
TL_POINTS = 21  # + 14 route's logits polled, 15 lnorm's latent sums in, 16 down done,
# 17 the latent's first block polled; the early GEMVs: 18 x polled (the first
# XRDY), 19 group 0 multiplied (every unit but ``group0_first``'s), 20
# ``group0_first``'s other groups' x polled

assert E0 + k2b.R_TASKS + k2b.L_TASKS <= BLOCKS and k2b.G_TASKS <= E0 - O0
assert E0_PAST + k2b.R_TASKS + k2b.L_TASKS <= BLOCKS and k2b.G_TASKS <= E0_PAST - O0

# ``dcp_merge``'s last: a debug build's region ids stay as they were
REGIONS = ("part", "wgt", "msq", "xrdy", "ar", "dg") + k2b.REGIONS + ("crdy", "cmb")

_STREAM = fx.Stream(None)


@dataclass(frozen=True)
class K2Build:
    # ``sym``: the field's short name in the kernel symbol (``symbol_params``)
    tokens: int = field(metadata={"sym": "s"})
    # the MLP AttnRes block sources
    nblocks: int = field(metadata={"sym": "nb"})
    eps: float = 1e-5  # mlp_res_norm
    out_eps: float = 1e-5  # post_attention_layernorm
    ln_eps: float = 1e-5  # the latent RMSNorm
    # the final reduce here (else the next layer's K1)
    reduce: bool = field(default=True, metadata={"sym": "r"})
    qlen: int = field(default=1, metadata={"sym": "q"})
    skip_padding: bool = field(default=False, metadata={"sym": "sp"})
    # a down batch's ug flags loaded under the batch before it (``stage_down``)
    down_peek: bool = field(default=False, metadata={"sym": "dk"})
    # ug rounds placed up to the queue's last ones (``run_ug``)
    ug_place: bool = field(default=False, metadata={"sym": "up"})
    # the sgu early task's weights loaded paired (``gemv.chunk_ops``): whole
    # lines, its pairs held to the select at its MFMAs. Unpaired, a slab a
    # load, for a width that spilled paired (``runner._lean_width``); only
    # that build's symbol names it (``symbol``)
    early_paired: bool = field(default=True, metadata={"sym": "ep"})
    # The hand-off switches (``HANDOFFS``), every one the same sums; a build
    # names one in its symbol only when it is on. The latent gathered before
    # the route is waited for (``k2b.load_latq``; the route's bitmaps past
    # the latent's LDS, ``k2b.mask_lds``).
    latq_first: bool = field(default=False, metadata={"sym": "lf"})
    # every pass's pairs in one poll: the route's RLOG and ROUTE, the
    # AttnRes and final reduces, lnorm (``k2b.stage_lnorm_batched``)
    batch_polls: bool = field(default=False, metadata={"sym": "bp"})
    # the router's K parts to every rank's RLOGP, added by the route
    # (``k2b.route_logits``): no part-to-part hop
    route_parts: bool = field(default=False, metadata={"sym": "rp"})
    # lnorm's sums of squares from the owner beside LATG (LSQ): no hop
    # between a rank's lnorm tasks (``k2b.stage_lnorm_batched``)
    ln_sq: bool = field(default=False, metadata={"sym": "lq"})
    # The front switches (``FRONT``), the same sums as well, each named in the
    # symbol only when on. Past one token group, the router's and latent's x
    # staged this many units ahead of their MFMAs (``k2b.early_units``; 0:
    # one, the default)
    early_ahead: int = field(default=0, metadata={"sym": "ea"})
    # two of the latent's 512-block passes a poll (``k2b.load_latq``)
    latq_batch: bool = field(default=False, metadata={"sym": "lb"})
    # the shared gate/up stages x once this rank's router and latent tasks
    # multiplied theirs (ESTG, ``k2b.early_compute``): x's bandwidth to them
    early_yield: bool = field(default=False, metadata={"sym": "ey"})
    # past one token group, the router's and latent's group 0 multiplied and
    # sent once group 0's x is out, the other groups' after theirs
    # (``k2b.early_compute``); at three groups their CTAs from ``E0_PAST``
    group0_first: bool = field(default=False, metadata={"sym": "gf"})
    # up to ``LATQ_FIRST_ROWS``, where the route is the later of the two
    # chains, its select on every wave (``k2b.stage_route_fast``;
    # ``route_parts`` builds)
    route_fast: bool = field(default=False, metadata={"sym": "rf"})
    # past one token group, the early GEMVs' x staged by LDS DMA, k2b.DMA_DEPTH
    # units in flight and no registers (``gemv.staged_units_dma``)
    early_dma: bool = field(default=False, metadata={"sym": "ed"})
    # a DSA layer's DCP LSE merge (aiter's mailbox combine, gated) in this
    # launch, up to ``dm.MAX_ROWS``: every CTA pushes its PBM partials, CTAs 0
    # .. combine them into the core rows, which o_proj waits for under its
    # weights (``dcp_merge``); the same bits as the combine's launch
    dcp_merge: bool = field(default=False, metadata={"sym": "dm"})
    # ``dcp_merge`` with W_UV here too: the attention's latent partials and
    # W_UV in, the PBM GEMM's launch gone (``dm.stage_uv_push``); other sums
    dcp_uv: bool = field(default=False, metadata={"sym": "du"})
    diag: bool = field(default=False, metadata={"sym": "g"})
    timeline: bool = field(default=False, metadata={"sym": "t"})


ABI = KernelAbi(
    (
        "core",
        "w_o",
        "prefix",
        "blocks",
        "blk_sm",
        "blk_sr",
        "st_idx",
        "st_stride",
        "ares_nw",
        "ares_qk",
        "in_nw",
        "w_gate",
        "bias",
        "w_ld",
        "w_sgu",
        "w_sd",
        "w13",
        "w13s",
        "w2",
        "w2s",
        "ln_w",
        "w_up",
        "out",
        "scratch",
        "plain",
        "queue",
        "peers",
        "rank",
        "layer",
        # 1 on a block-write layer: the prefix restarts at the o_proj output (a
        # runtime argument, not a build: one build serves both kinds of layer)
        "reset",
        "diag",
        "tl",
        # ``dcp_merge`` (a DSA layer's DCP LSE merge in this launch): the
        # attention's PBM partials [S, 96, 128] bf16, their LSEs [S, 96] f32,
        # the output gate [S, 1536] bf16 (its row stride) and the rows' local
        # key counts int32 [S]; 0 in every other build
        "dcp_o",
        "dcp_lse",
        "dcp_gate",
        "dcp_gate_sb",
        "dcp_rows",
        # ``dcp_uv``: W_UV [96, 128, 512] bf16 (``dcp_o`` the latent then)
        "dcp_wv",
    )
)


HANDOFFS = ("latq_first", "batch_polls", "route_parts", "ln_sq")
_SYM = {f.name: f.metadata.get("sym") for f in fields(K2Build)}
# past this width the latent lands after the route, so gathering it first
# only delays the route table (``latq_first``)
LATQ_FIRST_ROWS = 15


def handoffs_at(rows: int, on) -> dict:
    """The hand-off switches ``on`` (field -> on) a ``rows``-row build takes."""
    return {**on, "latq_first": bool(on.get("latq_first")) and rows <= LATQ_FIRST_ROWS}


FRONT = (
    "early_ahead",
    "latq_batch",
    "early_yield",
    "group0_first",
    "route_fast",
    "early_dma",
)
# ``early_ahead``'s depth when its switch is on (``front_at``)
EARLY_AHEAD = 3


def yield_pays(rows: int) -> bool:
    """``early_yield`` only within one token group whose x the shared gate/up
    stages in two slabs or more: with one slab it has no x to hold back, and
    past one group the router's and latent's units hold its tasks back longer
    than its x costs them."""
    return groups(rows) == 1 and len(gemv.slabs(k2b.HIDDEN, rows)) > 1


def front_at(rows: int, on) -> dict:
    """The front switches ``on`` (field -> on) a ``rows``-row build takes, each
    only where it changes the code (staging past one token group, two latent
    passes or more) or, ``early_yield``, where it pays (``yield_pays``);
    ``group0_first`` at two or three groups (at four the AttnRes CTAs reach
    the router's and latent's); ``route_fast`` up to ``LATQ_FIRST_ROWS``;
    ``early_dma`` past one token group."""
    return {
        "early_ahead": EARLY_AHEAD if on.get("early_ahead") and groups(rows) > 1 else 0,
        "latq_batch": bool(on.get("latq_batch")) and k2b.latq_passes(rows) > 1,
        "early_yield": bool(on.get("early_yield")) and yield_pays(rows),
        "group0_first": bool(on.get("group0_first")) and 2 <= groups(rows) <= 3,
        "route_fast": bool(on.get("route_fast")) and rows <= LATQ_FIRST_ROWS,
        "early_dma": bool(on.get("early_dma")) and groups(rows) > 1,
    }


def early_cta0(key: K2Build) -> int:
    """The router's first CTA, the latent's ``R_TASKS`` past it."""
    return E0_PAST if key.group0_first and groups(key.tokens) == 3 else E0


def peer_extra(key: K2Build) -> tuple:
    """The opt-in peer regions ``key`` pushes into (``k2b.EXTRA_PEER``, then
    ``dcp_merge``'s CMB)."""
    on = {"rlogp": key.route_parts, "lsq": key.ln_sq}
    cmb = ("cmb",) if key.dcp_merge else ()
    return tuple(r for r in k2b.EXTRA_PEER if on[r]) + cmb


def peer_layout(s, extra=()):
    """K2a's AR and DG regions, then K2b's (``extra``: its opt-in ones past
    them, then ``dcp_merge``'s CMB, sized for the widest step it takes):
    name -> (byte offset, bytes)."""
    pairs = {"ar": k2a.ar_pairs(s), "dg": k2a.dg_pairs(s), **k2b.peer_pairs(s, extra)}
    if "cmb" in extra:
        pairs["cmb"] = dm.cmb_pairs(min(s, dm.MAX_ROWS))
    return pair_layout(pairs.items())


def peer_bytes(s, extra=()):
    lay = peer_layout(s, extra)
    return max(o + n for o, n in lay.values())


def scratch_layout(key: K2Build) -> dict:
    s = key.tokens
    a = k2a.scratch_layout(k2a.AttnPostBuild(tokens=s, nblocks=key.nblocks))
    end = max(o + n for o, n in a.values())
    b = k2b.scratch_layout(k2b.MoeBuild(tokens=s))
    lay = dict(a)
    for name, (o, n) in b.items():
        lay[name] = ((end + 15) // 16 * 16 + o, n)
    if key.dcp_merge:
        # past every other region: the rest keep their offsets
        end = max(o + n for o, n in lay.values())
        lay["crdy"] = ((end + 15) // 16 * 16, dm.ctas(s) * 8)
    return lay


def scratch_bytes(key: K2Build) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


def plain_layout(key: K2Build) -> dict:
    """K2b's plain words, then the bf16 x rows K2a's AttnRes writes for K2b
    (XROW): in the step's ``plain`` buffer (``byte_layout``)."""
    s = key.tokens
    lay = k2b.plain_layout(k2b.MoeBuild(tokens=s))
    end = max(o + n for o, n in lay.values())
    lay = {**lay, **byte_layout((("xrow", s * HIDDEN * 2),), start=end)}
    if key.dcp_merge:
        # ``dcp_merge``'s core rows, past x's: a CTA still loading them never
        # sees an AttnRes CTA's x stores
        end = max(o + n for o, n in lay.values())
        lay = {**lay, **byte_layout((("core", dm.core_bytes(s)),), start=end)}
    return lay


def plain_bytes(key: K2Build) -> int:
    return max(o + n for o, n in plain_layout(key).values())


@traced
def stage_oproj(c, gi, take=None):
    """o_proj tasks gi, gi + 256 (< 448): every task's weights in flight at
    once (one memory latency, not two), then the MFMAs, a token group's core
    rows at a time. A CTA with one task loads its own slab again for the
    round it skips (cache hits), not task 447's on 64 CTAs at once.
    ``take`` (``dcp_merge``): the second round's task instead, a combine
    CTA's (``stage_oproj_merged``)."""
    if const_expr(take is not None):
        stage_oproj_merged(c, [gi, take])
        return
    # K2's bf16 GEMV weights (here, the MoE's early / shared down / up) a load
    # two slabs of 8 rows (``gemv.chunk_ops`` paired)
    ops = [
        k2a.o_loads(c, k2a.o_task_or(gi, gi + BLOCKS * j), paired=True)
        for j in range(O_ROUNDS)
    ]
    if const_expr(c.get("dcp_merge", False)):
        dm.wait_core(c)
    for g in range_constexpr(c["G"]):
        # ``stage_o`` ends at a barrier: the previous group's core rows are read
        cg = k2a.group_view(c, g)
        k2a.load_core(cg)
        for j in range_constexpr(O_ROUNDS):
            t = gi + BLOCKS * j
            if t < OTASKS:
                k2a.stage_o(cg, t, ops[j])


@traced
def stage_oproj_merged(c, tasks):
    """``stage_oproj`` of a ``dcp_merge`` build's AttnRes CTA: its tasks
    ``tasks`` (one round each; past 447 none), after the merged core rows."""
    ops = [
        k2a.o_loads(c, k2a.o_task_or(tasks[0], tasks[j]), paired=True)
        for j in range(O_ROUNDS)
    ]
    dm.wait_core(c)
    k2a.load_core(c)
    for j in range_constexpr(O_ROUNDS):
        if tasks[j] < OTASKS:
            k2a.stage_o(c, tasks[j], ops[j])


def merged_tasks(bid, s):
    """A ``dcp_merge`` build's AttnRes CTA bid: its own o_proj task and the
    one it takes over from combine CTA bid - ``dm.ctas`` (none past 2
    ``dm.ctas``: its second round's task, past 447). The combine CTAs take
    none: their weights would otherwise load only after their combine, and
    every AttnRes column waits on the slowest task."""
    n = dm.ctas(s)
    return o_slot(bid), (bid < 2 * n).select(o_slot(bid - n), o_slot(bid) + BLOCKS)


@traced
def stage_attnres(c, task, g, on, tls):
    """Task ``task`` (< NA) of token group g's AttnRes seam: the reduced o_proj
    -> slice -> gate (tasks 0 .. 15) -> mix -> x rows, XRDY. Group g runs on
    CTAs 56 g ..: the groups' hand-off chains side by side."""
    cg = k2a.group_view(c, g)
    enter_stage("k2.ar")
    # the slice's sources and weights in flight across the reduce's wait
    sld = slice_loads(cg, task)
    k2a.stage_reduce(cg, task)
    stamp(on, tls, c["tid"], 1)
    enter_stage("k2.slice")
    slice_compute(cg, task, sld)
    stamp(on, tls, c["tid"], 2)
    enter_stage("k2.gate")
    if task < cg["S"]:
        stage_gate(cg, task)
    stamp(on, tls, c["tid"], 8)
    enter_stage("k2.mix")
    stage_mix(cg, task)
    stamp(on, tls, c["tid"], 9)


@traced
def stage_attnres_far(c, bid, on, tls):
    """CTA bid's AttnRes task of the groups past the first (CTAs 56 .., after
    their o_proj, before their early GEMV: that waits for every group's x)."""
    for g in range_constexpr(1, c["G"]):
        if (bid >= NA * g) & (bid < NA * (g + 1)):
            stage_attnres(c, bid - NA * g, g, on, tls)


@traced
def stage_routes(c, bid):
    """CTA bid (< NA) after the AttnRes seam: route tokens bid, bid + 56, .."""
    s = c["S"]
    enter_stage("k2.route")
    for i in range_constexpr(-(-s // NA)):
        if bid + NA * i < s:
            k2b.stage_route(c, bid + NA * i)
    stamp(c["tl_on"], c["tls"], c["tid"], 10)


_BUILDS: dict = {}


def padding_supported(key: K2Build):
    return key.skip_padding and key.tokens == 64 and key.qlen in (1, 4)


def symbol(key: K2Build) -> str:
    """``key``'s kernel symbol. Only the lean (unpaired) build names ``ep``:
    the default's symbol is what log readers match, and LLVM's register
    choice can shift with the symbol alone."""
    sym = symbol_params(key)
    if key.early_paired:
        del sym["ep"]
    for name in HANDOFFS + FRONT + ("dcp_merge", "dcp_uv"):
        if not getattr(key, name):
            del sym[_SYM[name]]
    return kernel_symbol("k3_mono_k2", **sym)


def build(key: K2Build):
    if key in _BUILDS:
        return _BUILDS[key]
    s, ns = key.tokens, key.nblocks + 1
    skip_padding = padding_supported(key)
    # past one token group (``TG``) the per-token stages run a group at a
    # time, so their LDS holds one group; the latent ug multiplies is the
    # step's (``UgLds``). The width's real bound is LDS (64 rows fit).
    G, sg = groups(s), min(s, TG)
    # every group's XRDY flags polled at once (``early_compute``)
    assert s >= 1 and NA * G <= THREADS
    # ``route_fast`` adds the parts' logits (RLOGP) itself
    assert key.route_parts or not key.route_fast, key
    # ``dcp_merge``: one token group, its combine on its AttnRes CTAs
    assert not key.dcp_merge or s <= dm.MAX_ROWS, key
    assert key.dcp_merge or not key.dcp_uv, key
    # the early GEMVs stage their K slice a slab at a time; ``xl`` holds the
    # widest slab any of the three kinds asks for (one slab, i.e. the whole
    # slice, at every row count up to 8)
    xcols = max(gemv.slab_width(k2b.early_shape(kind)[0], sg) for kind in (0, 1, 2))
    # the shared down's h rows of every group are in ``xl`` at once
    assert s * (k2b.SI + gemv.LDS_PAD) <= sg * (xcols + gemv.LDS_PAD)
    lay = scratch_layout(key)
    plain_lay = plain_layout(key)
    extra = peer_extra(key)
    play = peer_layout(s, extra)
    RouteLds = k2b.route_lds(s)
    batched_ln = key.batch_polls or key.ln_sq
    e0 = early_cta0(key)
    stage_lnorm = k2b.stage_lnorm_batched if batched_ln else k2b.stage_lnorm

    xl_words = sg * (xcols + gemv.LDS_PAD) // 2
    if key.early_dma:
        xl_words = max(xl_words, k2b.dma_words())

    @fx.struct
    class EarlyLds:
        xl: fx.Array[fx.Int32, xl_words, 16]

    @fx.struct
    class AttnLds:
        vals: fx.Array[fx.Float32, sg * ns * COLS, 16]
        dl: fx.Array[fx.Float32, sg * COLS, 16]

    @fx.union
    class StageLds:
        early: EarlyLds
        attn: AttnLds
        ug: k2b.ug_lds(s)
        down: k2b.down_lds(s)
        rmask: k2b.mask_lds(s, key.latq_first)
        rsel: k2b.RouteSelLds

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        tls: fx.Array[fx.Int64, TL_POINTS, 16]

    keyed = key_tuple(key, _SOURCES)
    name = symbol(key)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2(
        core: Int64,
        w_o: Int64,
        prefix: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        st_idx: Int64,
        st_stride: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_gate: Int64,
        bias: Int64,
        w_ld: Int64,
        w_sgu: Int64,
        w_sd: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        ln_w: Int64,
        w_up: Int64,
        out: Int64,
        scratch: Int64,
        plain: Int64,
        queue: Int64,
        peers: Int64,
        rank: Int32,
        layer: Int32,
        reset: Int32,
        diag: Int64,
        tl: Int64,
        dcp_o: Int64,
        dcp_lse: Int64,
        dcp_gate: Int64,
        dcp_gate_sb: Int32,
        dcp_rows: Int64,
        dcp_wv: Int64,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Smem).peek()
        rl = alloc.allocate(RouteLds).peek()
        st = alloc.allocate(StageLds)
        el, al, ul, dl = st.early.peek(), st.attn.peek(), st.ug.peek(), st.down.peek()
        rsel = st.rsel.peek()
        # ``layer`` is this launch's slot of the step; the step's first kernel
        # finds every pair zeroed and peer-fenced
        if const_expr(key.diag):
            mb = Mailbox(layer, diag, region_ids(REGIONS))
        else:
            mb = Mailbox(layer)
        bases = peer_bases(peers, TP_)
        own = load_ptr64(peers, rank)
        peer = {}
        for region in k2b.PEER_REGIONS + ("ar", "dg") + extra:
            off = play[region][0]
            peer[region] = [preg(b, off, region) for b in bases]
            peer[region + "_own"] = preg(own, off, region)
        c = {
            "S": s,
            "qlen": key.qlen,
            "skip_padding": skip_padding,
            "down_peek": key.down_peek,
            "ug_place": key.ug_place,
            "G": G,
            "NS": ns,
            "NB": key.nblocks,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "rank": rank,
            "delta": True,
            "reset": reset,
            "debug": False,
            "eps": key.eps,
            "out_eps": key.out_eps,
            "ln_eps": key.ln_eps,
            "early_paired": key.early_paired,
            "latq_first": key.latq_first,
            "batch_polls": key.batch_polls,
            "route_parts": key.route_parts,
            "ln_sq": key.ln_sq,
            "early_ahead": key.early_ahead,
            "latq_batch": key.latq_batch,
            "early_yield": key.early_yield,
            "group0_first": key.group0_first,
            "route_fast": key.route_fast,
            "early_dma": key.early_dma,
            "dcp_merge": key.dcp_merge,
            "put": mb.put,
            "put_bf": mb.put_bf,
            "put_words": mb.put_words,
            "poll": mb.poll,
            "peek": mb.peek,
            "stale": mb.stale,
            "queue": queue,
            "red": lds.red.ptr,
            "peer": peer,
            "ar_peer": peer["ar"],
            "ar_own": peer["ar_own"],
            "dg_peer": peer["dg"],
            "dg_own": peer["dg_own"],
            "xl": el.xl.ptr,
            "rcand": rsel.cand.ptr,
            "rsig": rsel.sig.ptr,
            "vals": al.vals.ptr,
            "delta_lds": al.dl.ptr,
            "latq": ul.latq.ptr,
            "latsc": ul.latsc.ptr,
            "av": ul.av.ptr,
            "contrib": dl.contrib.ptr,
            "scan": rl.scan.ptr,
            "rt": k2b.route_table(rl, st.rmask.peek()),
            "xbuf": plain + fx.Int64(plain_lay["xrow"][0]),
            "xflags": NA * G,
            "tl_on": key.timeline,
            "tls": lds.tls.ptr,
            "inter": plain + fx.Int64(plain_lay["inter"][0]),
            "isc": plain + fx.Int64(plain_lay["isc"][0]),
            "ln": plain + fx.Int64(plain_lay["ln"][0]),
            "shp": plain + fx.Int64(plain_lay["shp"][0]),
            "args": {
                "st_idx": st_idx,
                "st_stride": st_stride,
                "core": core,
                "w_o": w_o,
                "prefix": prefix,
                "blocks": blocks,
                "blk_sm": blk_sm,
                "blk_sr": blk_sr,
                "ares_nw": ares_nw,
                "ares_qk": ares_qk,
                "in_nw": in_nw,
                "x_dbg": 0,
                "w_gate": w_gate,
                "bias": bias,
                "w_ld": w_ld,
                "w_sgu": w_sgu,
                "w_sd": w_sd,
                "w13": w13,
                "w13s": w13s,
                "w2": w2,
                "w2s": w2s,
                "ln_w": ln_w,
                "w_up": w_up,
                "out": out,
                "dcp_o": dcp_o,
                "dcp_lse": dcp_lse,
                "dcp_gate": dcp_gate,
                "dcp_gate_sb": dcp_gate_sb,
                "dcp_rows": dcp_rows,
                "dcp_wv": dcp_wv,
            },
        }
        if const_expr(key.dcp_merge):
            # the core rows are this launch's: merged into ``plain``, read
            # there at device scope (``k2a.load_core``)
            c["args"]["core"] = plain + fx.Int64(plain_lay["core"][0])
            c["core_cm"] = CM_DEV
            c["crdy"] = sreg(scratch, lay["crdy"][0], "crdy")
        for region in (
            "part",
            "wgt",
            "msq",
            "xrdy",
            "sgu",
            "h",
            "rpart",
            "lpart",
            "route",
            "ugf",
            "lmsq",
            "lnrdy",
            "shrdy",
        ):
            c[region] = sreg(scratch, lay[region][0], region)
        if const_expr(key.early_yield):
            c["estg"] = sreg(scratch, lay["estg"][0], "estg")
        on, tls = key.timeline, lds.tls.ptr
        stamp_begin(on, tls, tid, TL_POINTS)
        # ---- ``dcp_merge``: the PBM partials pushed before any weight load (a
        # load waits for every older one), then the combine on CTAs 0 ..
        if const_expr(key.dcp_merge):
            enter_stage("k2.cmb")
            if const_expr(key.dcp_uv):
                dm.stage_uv_push(c)
            dm.stage_push(c, data=not key.dcp_uv)
            if bid < dm.ctas(s):
                dm.stage_combine(c)
        # ---- o_proj on every CTA (``o_slot``)
        eb = bid - e0
        lb = eb - k2b.R_TASKS
        is_r = (bid >= e0) & (eb < k2b.R_TASKS)
        is_l = (bid >= e0 + k2b.R_TASKS) & (lb < k2b.L_TASKS)
        # o_proj first (every AttnRes CTA waits on the slowest partial; loads
        # retire in order), the early weights after: they land before x does
        if bid >= O0:
            enter_stage("k2.o")
            stage_oproj(c, o_slot(bid))
            stamp(on, tls, tid, 1)
            stage_attnres_far(c, bid, on, tls)
        enter_stage("k2.early")
        if is_r:
            rops = k2b.early_loads(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS)
            k2b.early_compute(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS, rops)
        if is_l:
            lops = k2b.early_loads(c, 1, lb // k2b.L_PARTS, lb % k2b.L_PARTS)
            k2b.early_compute(c, 1, lb // k2b.L_PARTS, lb % k2b.L_PARTS, lops)
        if (bid >= O0) & ~is_r & ~is_l & (bid - O0 < k2b.G_TASKS):
            gi = bid - O0
            k2b.early_compute(c, 2, gi, 0, k2b.early_loads(c, 2, gi, 0))
        # ---- AttnRes: the reduced o_proj -> x; then route
        if bid < NA:
            enter_stage("k2.o")
            if const_expr(key.dcp_merge):
                # bound before the traced ``if``: a name its branch binds is
                # not seen past it
                first, take = merged_tasks(bid, s)
                if bid >= dm.ctas(s):
                    stage_oproj(c, first, take)
            else:
                stage_oproj(c, o_slot(bid))
            stage_attnres(c, bid, 0, on, tls)
            stamp(on, tls, tid, 13)
            stage_routes(c, bid)
        if bid >= NA:
            stamp(on, tls, tid, 2)
        # ---- the routed experts
        # the route table first: its bitmaps share LDS with the latent
        # (``k2b.mask_lds``); ``latq_first``: the latent, which lands before
        # the route, gathered while the route is still coming
        enter_stage("k2.ug")
        if const_expr(key.latq_first):
            k2b.load_latq(c)
            stamp(on, tls, tid, 12)
            nu = k2b.load_route(c)
            stamp(on, tls, tid, 11)
        else:
            nu = k2b.load_route(c)
            stamp(on, tls, tid, 11)
            k2b.load_latq(c)
            stamp(on, tls, tid, 12)
        if const_expr(skip_padding):
            if nu > 0:
                k2b.run_ug(c, bid, nu)
        else:
            k2b.run_ug(c, bid, nu)
        stamp(on, tls, tid, 3)
        # the shared SiTU after ug, on the shared down's CTAs: only the shared
        # down reads it (before ug it held the AttnRes CTAs' ug start back)
        enter_stage("k2.h")
        k2b.run_h(c, bid)
        enter_stage("k2.down")
        if bid < k2b.DOWN_TASKS:
            # the first w2 batch in flight before any ug flag is waited for
            if const_expr(skip_padding):
                if nu > 0:
                    dops = k2b.down_loads(c, bid, nu, fx.min(c["wave"], nu - 1))
                    k2b.stage_down(c, bid, nu, dops)
                else:
                    k2b.publish_down(c, bid, contributions=False)
            else:
                dops = k2b.down_loads(c, bid, nu, fx.min(c["wave"], nu - 1))
                k2b.stage_down(c, bid, nu, dops)
            stamp(on, tls, tid, 16)
        enter_stage("k2.sdown")
        k2b.run_sdown(c, bid, w_sd)
        stamp(on, tls, tid, 4)
        enter_stage("k2.lnorm")
        if (bid >= k2b.LN0) & (bid < k2b.LN0 + k2b.LN_TASKS):
            stage_lnorm(c, bid - k2b.LN0)
        # a wide step's lnorm tasks' second halves on CTAs 0 .., which wait
        # for LN anyway (up's)
        if const_expr(k2b.ln_halves(c["S"]) > 1):  # noqa: SIM102
            if bid < k2b.LN_TASKS:
                stage_lnorm(c, bid, 1)
        stamp(on, tls, tid, 5)
        enter_stage("k2.up")
        k2b.run_up(c, bid)
        stamp(on, tls, tid, 6)
        # compile-time gate outside, traced condition inside: `and` does not
        # combine a Python bool with a traced value
        enter_stage("k2.final")
        if const_expr(key.reduce):  # noqa: SIM102
            if (bid >= k2b.RED0) & (bid < k2b.RED0 + k2b.RED_TASKS):
                k2b.stage_reduce(c, bid - k2b.RED0)
        stamp(on, tls, tid, 7)
        stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        core: Int64,
        w_o: Int64,
        prefix: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        st_idx: Int64,
        st_stride: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_gate: Int64,
        bias: Int64,
        w_ld: Int64,
        w_sgu: Int64,
        w_sd: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        ln_w: Int64,
        w_up: Int64,
        out: Int64,
        scratch: Int64,
        plain: Int64,
        queue: Int64,
        peers: Int64,
        rank: Int32,
        layer: Int32,
        reset: Int32,
        diag: Int64,
        tl: Int64,
        dcp_o: Int64,
        dcp_lse: Int64,
        dcp_gate: Int64,
        dcp_gate_sb: Int32,
        dcp_rows: Int64,
        dcp_wv: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k2(
            core,
            w_o,
            prefix,
            blocks,
            blk_sm,
            blk_sr,
            st_idx,
            st_stride,
            ares_nw,
            ares_qk,
            in_nw,
            w_gate,
            bias,
            w_ld,
            w_sgu,
            w_sd,
            w13,
            w13s,
            w2,
            w2s,
            ln_w,
            w_up,
            out,
            scratch,
            plain,
            queue,
            peers,
            rank,
            layer,
            reset,
            diag,
            tl,
            dcp_o,
            dcp_lse,
            dcp_gate,
            dcp_gate_sb,
            dcp_rows,
            dcp_wv,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(k2, launch)
    _BUILDS[key] = launch
    return launch


TP_ = k2b.TP
