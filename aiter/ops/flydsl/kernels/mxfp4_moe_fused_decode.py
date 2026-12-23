# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""One-launch MXMOE decode: GEMM1 (gate-up + activation + MX quant) and GEMM2.

The grid holds the GEMM1 tiles first, then the GEMM2 tiles. A GEMM1 tile runs
the standalone ``_gemm1_body`` with write-through intermediate stores, then
bumps its M block's ready counter. A GEMM2 tile of that M block waits for the
counter, then runs the standalone GEMM2 tile, so the per-route math of both
stages is unchanged. Hardware dispatches workgroups in launch order, so every
GEMM1 tile is resident or finished before the first GEMM2 tile can wait.

Ready counters: one int32 per M block, ``READY_STRIDE`` dwords apart, zero
before the first launch. Each launch adds exactly ``READY_PERIOD`` to the
counter of every active M block (``NUM_N1`` GEMM1 arrivals, then a top-up from
the ``NUM_N2`` GEMM2 tiles), so the low bits are zero again at the next launch
and the buffer is never reset. Two launches sharing one counter buffer must
not overlap.

The wait is bounded: a tile whose GEMM1 tiles never count in traps after
``WAIT_DEADLINE_TICKS``.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, rocdl
from flydsl.expr.typing import T

from . import communication_ops_utils as comm_ops
from .mxfp4_gemm1 import NXCD, _gemm1_body, gemm1_compile_plan, gemm1_xcd_tile
from .mxfp4_gemm_common import _global_i32_at, _udiv, _umod
from .mxmoe_dispatcher import compile_gemm2_a4w4_port

READY_PERIOD = 1 << 16
READY_STRIDE = 32
# sc0|sc1: the intermediate is written through to memory for other XCDs.
WRITE_THROUGH = 0x11
# sc1: GEMM2 reads the intermediate past the L1 and L2 of its own XCD.
DEVICE_COHERENT = 0x10
# A GEMM2 tile waits only for GEMM1 tiles of its own launch on its own GPU, well
# under a millisecond. Past 5 s of the 100 MHz clock they are not coming, and the
# wait traps: that ends the process instead of hanging a server without a word.
# A serving watchdog set to 10 s or more fires later than this.
WAIT_DEADLINE_TICKS = 5 * 100_000_000
# polls between two looks at the clock; must be a power of two
WAIT_CHECK_POLLS = 64


@flyc.jit
def _wait_ready(addr_i64, need):
    start = comm_ops.memrealtime()
    polls = fx.Int32(0)
    cur = fx.Int32(comm_ops.load_i32_global_agent(addr_i64)) & fx.Int32(
        READY_PERIOD - 1
    )
    while cur < fx.Int32(need):
        rocdl.s_sleep(1)
        polls = polls + fx.Int32(1)
        if (polls & fx.Int32(WAIT_CHECK_POLLS - 1)) == fx.Int32(0):
            if comm_ops.memrealtime() - start > fx.Int64(WAIT_DEADLINE_TICKS):
                comm_ops._device_trap()
        cur = fx.Int32(comm_ops.load_i32_global_agent(addr_i64)) & fx.Int32(
            READY_PERIOD - 1
        )
    return cur


def compile_mxfp4_moe_fused_decode(
    *,
    D_HIDDEN,
    D_INTER,
    NE,
    BM=16,
    BN1=256,
    BK1=256,
    use_nt1=True,
    inline_quant=True,
    prefetch_hidden=False,
    interleave=True,
    xcd_swizzle=0,
    a_dtype="fp8",
    act="situv2",
    situ_beta=1.0,
    situ_linear_beta=1.0,
    swiglu_limit=7.0,
    BN2=128,
    BK2=128,
    use_nt2=True,
    SBM=16,
    g2_bf16_lds=None,
    HIDDEN_MAX=8192,
    post_misched=False,
    poll_all_lanes=False,
    coherent_inter=True,
):
    """Compile the fused BM16 FP8-intermediate decode kernel.

    Supports the served K3.1 decode pair: native-scale BM16 GEMM1 with an FP8
    intermediate and the layout-v2 BM16 atomic bf16 GEMM2, no bias, no EP.
    ``post_misched`` sets LLVM's post-RA scheduler for the whole kernel: the
    standalone GEMM2 disables it at BM16, the standalone GEMM1 keeps it.

    ``poll_all_lanes``: every lane of a GEMM2 tile polls its ready counter with
    a device-coherent load, with no barrier and no acquire fence.

    ``coherent_inter``: GEMM2 loads the intermediate device-coherent, as GEMM1
    stores it. Without it a load may hit an old line: a 128-byte line of the
    intermediate has two GEMM1 tiles as writers (payload tiles 2i and 2i + 1,
    scale tiles i and i + 2), which can run on different XCDs, and one of those
    XCDs may be the reader's. Off only to measure what the flag costs.
    """
    if BM != 16 or SBM != 16:
        raise AssertionError(f"fused decode needs BM=SBM=16, got BM={BM} SBM={SBM}")
    plan1 = gemm1_compile_plan(
        BM,
        use_nt1,
        inline_quant,
        prefetch_hidden=prefetch_hidden,
        D_HIDDEN=D_HIDDEN,
        D_INTER=D_INTER,
        NE=NE,
        BN=BN1,
        BK=BK1,
        interleave=interleave,
        xcd_swizzle=xcd_swizzle,
        a_dtype=a_dtype,
        out_dtype="fp8",
        act=act,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        swiglu_limit=swiglu_limit,
        native_scale_layout=True,
    )
    NUM_N1 = plan1.NUM_N_BLOCKS
    if D_HIDDEN % BN2:
        raise AssertionError(f"D_HIDDEN={D_HIDDEN} must be a multiple of BN2={BN2}")
    NUM_N2 = D_HIDDEN // BN2
    top_up = READY_PERIOD - NUM_N1 - (NUM_N2 - 1)
    assert top_up > 0 and READY_PERIOD - NUM_N2 >= NUM_N1
    block_threads = plan1.block_threads
    assert block_threads == 256, "GEMM2 tiles run 256 threads"

    @fx.struct
    class Gemm1Storage:
        raw: fx.Array[fx.Uint8, plan1.lds_bytes, 16]

    def compose(*, module_name, emit_gemm2_tile, shared_storage):
        name = (
            f"mxmoe_fused_decode_{plan1.name_suffix}_bn2{BN2}_bk2{BK2}"
            f"{'_nt2' if use_nt2 else ''}{'' if post_misched else '_nopm'}"
            f"{'_poll' if poll_all_lanes else ''}{'_dc' if coherent_inter else ''}"
        )

        @flyc.kernel(name=name, known_block_size=[block_threads, 1, 1])
        def fused_kernel(
            arg_hidden: fx.Int64,
            i32_hidden_row_stride_bytes: fx.Int32,
            arg_ascale1: fx.Int64,
            arg_w1: fx.Int64,
            arg_w1_scale: fx.Int64,
            arg_eids: fx.Int64,
            arg_cumsum: fx.Int64,
            arg_mind: fx.Int64,
            arg_stids: fx.Int64,
            arg_sweights: fx.Int64,
            arg_inter: fx.Int64,
            arg_inter_scale: fx.Int64,
            arg_w2: fx.Int64,
            arg_w2_scale: fx.Int64,
            arg_out: fx.Int64,
            arg_ready: fx.Int64,
            i32_ntok: fx.Int32,
            i32_max_m_blocks: fx.Int32,
            i32_inter: fx.Int32,
            i32_hidden: fx.Int32,
            i32_g1_slots: fx.Int32,
        ):
            tid = fx.Int32(gpu.thread_id("x"))
            bx = fx.Int32(gpu.block_id("x"))
            lane = tid % 64
            wave = rocdl.readfirstlane(T.i32, tid // 64)
            total_m_blocks = _udiv(_global_i32_at(arg_cumsum, fx.Int32(0)), BM)
            smem = fx.SharedAllocator()
            lds1 = smem.allocate(Gemm1Storage).peek()
            lds2 = smem.allocate(shared_storage).peek()

            if bx < i32_g1_slots:
                bound1 = total_m_blocks * fx.Int32(NUM_N1)
                xq = _udiv(bound1, NXCD)
                xr = _umod(bound1, NXCD)
                if bx < bound1:
                    if const_expr(xcd_swizzle > 0):
                        tile = gemm1_xcd_tile(
                            bx, xq, xr, total_m_blocks, NUM_N1, xcd_swizzle
                        )
                    else:
                        tile = bx
                    _gemm1_body(
                        lds1.raw.ptr,
                        arg_hidden,
                        arg_ascale1,
                        arg_w1,
                        arg_w1_scale,
                        arg_eids,
                        arg_mind,
                        arg_inter,
                        arg_inter_scale,
                        arg_hidden,
                        i32_hidden_row_stride_bytes,
                        arg_w1,
                        tile,
                        lane,
                        wave,
                        use_nt1,
                        i32_ntok,
                        total_m_blocks,
                        BM=BM,
                        BN=BN1,
                        BK=BK1,
                        inline_quant=inline_quant,
                        prefetch_hidden=prefetch_hidden,
                        a_dtype=a_dtype,
                        out_dtype="fp8",
                        act=act,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        swiglu_limit=swiglu_limit,
                        enable_bias=False,
                        K=D_HIDDEN,
                        N_OUT=plan1.N_OUT,
                        NE=NE,
                        interleave=interleave,
                        native_scale_layout=True,
                        num_waves=4,
                        k_wave=1,
                        epi_splits=plan1.epi_splits,
                        k_stages=plan1.k_stages,
                        out_cache_modifier=WRITE_THROUGH,
                    )
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                    gpu.barrier()
                    if tid == fx.Int32(0):
                        done_m_block = tile // fx.Int32(NUM_N1)
                        comm_ops.atomic_add_agent_one_as(
                            arg_ready
                            + fx.Int64(done_m_block) * fx.Int64(READY_STRIDE * 4),
                            fx.Int32(1),
                        )
            else:
                # GEMM2 slots follow GEMM1's XCD-contiguous M order, so the M
                # blocks an XCD finishes first are the ones its GEMM2 tiles
                # wait on, and their intermediate rows are still in its L2.
                q = bx - i32_g1_slots
                bound2 = total_m_blocks * fx.Int32(NUM_N2)
                if q < bound2:
                    xc = _umod(q, NXCD)
                    xq2 = _udiv(bound2, NXCD)
                    xr2 = _umod(bound2, NXCD)
                    unit = xc * xq2 + (xc < xr2).select(xc, xr2) + _udiv(q, NXCD)
                    m_block = _udiv(unit, NUM_N2)
                    n_block = unit - m_block * fx.Int32(NUM_N2)
                    ready = arg_ready + fx.Int64(m_block) * fx.Int64(READY_STRIDE * 4)
                    top_up_add = (n_block == fx.Int32(0)).select(
                        fx.Int32(top_up), fx.Int32(1)
                    )
                    if const_expr(poll_all_lanes):
                        _wait_ready(ready, NUM_N1)
                    else:
                        if tid == fx.Int32(0):
                            _wait_ready(ready, NUM_N1)
                            # Past the wait the top-up cannot release anyone early;
                            # it only returns the low bits to zero for the next launch.
                            comm_ops.atomic_add_agent_one_as(ready, top_up_add)
                            comm_ops.fence_agent_acquire()
                        gpu.barrier()
                    emit_gemm2_tile(
                        arg_inter,
                        arg_inter_scale,
                        arg_w2,
                        arg_w2_scale,
                        arg_eids,
                        arg_stids,
                        arg_sweights,
                        arg_out,
                        arg_out,
                        m_block,
                        n_block,
                        lane,
                        wave,
                        i32_ntok,
                        i32_max_m_blocks,
                        i32_inter,
                        i32_hidden,
                        lds2,
                    )
                    if const_expr(poll_all_lanes):
                        # The last top-up returns the low bits to zero, so it
                        # waits until every wave of this tile is past its poll.
                        gpu.barrier()
                        if tid == fx.Int32(0):
                            comm_ops.atomic_add_agent_one_as(ready, top_up_add)

        def launch(
            arg_hidden: fx.Int64,
            i32_hidden_row_stride_bytes: fx.Int32,
            arg_ascale1: fx.Int64,
            arg_w1: fx.Int64,
            arg_w1_scale: fx.Int64,
            arg_eids: fx.Int64,
            arg_cumsum: fx.Int64,
            arg_mind: fx.Int64,
            arg_stids: fx.Int64,
            arg_sweights: fx.Int64,
            arg_inter: fx.Int64,
            arg_inter_scale: fx.Int64,
            arg_w2: fx.Int64,
            arg_w2_scale: fx.Int64,
            arg_out: fx.Int64,
            arg_ready: fx.Int64,
            i32_ntok: fx.Int32,
            i32_max_m_blocks: fx.Int32,
            i32_inter: fx.Int32,
            i32_hidden: fx.Int32,
            i32_g1_slots: fx.Int32,
            i32_grid: fx.Int32,
            stream: fx.Stream,
        ):
            fused_kernel(
                arg_hidden,
                i32_hidden_row_stride_bytes,
                arg_ascale1,
                arg_w1,
                arg_w1_scale,
                arg_eids,
                arg_cumsum,
                arg_mind,
                arg_stids,
                arg_sweights,
                arg_inter,
                arg_inter_scale,
                arg_w2,
                arg_w2_scale,
                arg_out,
                arg_ready,
                i32_ntok,
                i32_max_m_blocks,
                i32_inter,
                i32_hidden,
                i32_g1_slots,
            ).launch(
                grid=(fx.Int64(i32_grid), 1, 1),
                block=(block_threads, 1, 1),
                stream=stream,
            )

        launch.__name__ = f"launch_{name}"
        return flyc.jit(launch)

    launch = compile_gemm2_a4w4_port(
        BM=BM,
        BN=BN2,
        BK=BK2,
        use_nt=use_nt2,
        HIDDEN_MAX=HIDDEN_MAX,
        epilog="atomic",
        INTER_MAX=D_INTER,
        a_dtype="fp8",
        b_dtype="fp4",
        topk=1,
        SBM=SBM,
        g2_bf16_lds=g2_bf16_lds,
        out_dtype="bf16",
        _composition=compose,
        _input_cache_modifier=DEVICE_COHERENT if coherent_inter else 0,
    )
    llvm_opts = dict(plan1.llvm_opts)
    llvm_opts.update(launch.compile_hints.get("llvm_options", {}))
    if post_misched:
        llvm_opts.pop("enable-post-misched", None)
    else:
        llvm_opts["enable-post-misched"] = False
    launch.compile_hints["llvm_options"] = llvm_opts
    return launch
