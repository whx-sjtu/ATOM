# SPDX-License-Identifier: MIT
"""The SDMA puts kernel of `shared_weight_gather` (FlyDSL, MORI CCO).

AITER's `sdma_rs` puts kernel with one change: every peer gets the same
source, this rank's slot, at the same arena offset (an all-gather), where the
reduce-scatter sends each peer its own rows. Imported only when the gather is
built (needs FlyDSL and MORI with CCO SDMA, as AITER's MegaMoE prefill).
"""

# (no `from __future__ import annotations`: FlyDSL reads the @kernel parameters'
# annotations as types; aiter sdma_rs.py documents the fault string annotations
# cause, and its launcher fix for 64-bit addresses lowered as Int32)
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.communication import sdma_bitcode
from aiter.ops.flydsl.kernels.mega_moe_tp.common import i32
from aiter.ops.flydsl.kernels.mega_moe_tp.sdma_rs import NPUT, QUEUE
from flydsl.compiler.extern_link import link_extern
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.extern import ffi


@functools.cache
def compile_gather_puts(tp: int):
    put_ptr = link_extern(
        ffi(
            "cco_sdma_put_ptr_rsig__thread",
            ["uint64", "int32", "uint64", "uint64", "uint64", "int32"],
            "int32",
        ),
        bitcode_path=sdma_bitcode(),
    )

    @flyc.kernel(name=f"sdma_weight_gather_puts_tp{tp}", known_block_size=[64, 1, 1])
    def kernel(
        dc: fx.Int64,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        p4: fx.Int64,
        p5: fx.Int64,
        p6: fx.Int64,
        p7: fx.Int64,
        base: fx.Int64,
        off: fx.Int64,
        nbytes: fx.Int64,
        piece: fx.Int64,
        rank: fx.Int32,
    ):
        # lane p posts this rank's arena bytes [off, off + nbytes) to the same
        # offset of peer p's arena
        lane = fx.Int32(gpu.thread_id("x"))
        peers = [p0, p1, p2, p3, p4, p5, p6, p7]
        pb = peers[0]
        for j in range_constexpr(1, 8):
            pb = (lane == i32(j)).select(peers[j], pb)
        if lane < i32(tp):  # noqa: SIM102 - preserve FlyDSL branches
            if lane != rank:
                s0 = base + off
                d0 = fx.Int64(pb) + off
                for i in range_constexpr(NPUT):
                    o = piece * fx.Int64(i)
                    if o < nbytes:
                        n = nbytes - o
                        n = (n < piece).select(n, piece)
                        put_ptr(dc, lane, d0 + o, s0 + o, n, i32(QUEUE))

    @flyc.jit
    def launch(
        dc: fx.Int64,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        p4: fx.Int64,
        p5: fx.Int64,
        p6: fx.Int64,
        p7: fx.Int64,
        base: fx.Int64,
        off: fx.Int64,
        nbytes: fx.Int64,
        piece: fx.Int64,
        rank: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            dc, p0, p1, p2, p3, p4, p5, p6, p7, base, off, nbytes, piece, rank
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch
