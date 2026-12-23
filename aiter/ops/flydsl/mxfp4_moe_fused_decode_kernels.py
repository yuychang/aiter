# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host launcher of the one-launch MXMOE decode kernel (GEMM1 + GEMM2)."""

import functools

import torch

from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

# Ready-counter buffers by device index. Every launch on a device advances the
# same counters, so two fused launches must never run concurrently on one
# device (e.g. on two streams). Allocated on the first eager call, so a graph
# captured on any stream after an eager warm-up can use them. Replaced buffers
# stay alive: a captured graph keeps their address.
_READY = {}
_RETIRED = []
_MIN_READY_BLOCKS = 4096


@functools.cache
def _get_compiled_fused_decode(
    D_HIDDEN,
    D_INTER,
    NE,
    BN1,
    BK1,
    use_nt1,
    prefetch_hidden,
    interleave,
    xcd_swizzle,
    act,
    situ_beta,
    situ_linear_beta,
    swiglu_limit,
    BN2,
    BK2,
    use_nt2,
    g2_bf16_lds,
    post_misched,
    poll_all_lanes,
    coherent_inter,
):
    from .kernels.mxfp4_moe_fused_decode import compile_mxfp4_moe_fused_decode

    return compile_mxfp4_moe_fused_decode(
        D_HIDDEN=D_HIDDEN,
        D_INTER=D_INTER,
        NE=NE,
        BN1=BN1,
        BK1=BK1,
        use_nt1=use_nt1,
        prefetch_hidden=prefetch_hidden,
        interleave=interleave,
        xcd_swizzle=xcd_swizzle,
        act=act,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        swiglu_limit=swiglu_limit,
        BN2=BN2,
        BK2=BK2,
        use_nt2=use_nt2,
        g2_bf16_lds=g2_bf16_lds,
        post_misched=post_misched,
        poll_all_lanes=poll_all_lanes,
        coherent_inter=coherent_inter,
    )


def ready_counters(device, m_blocks):
    """The device's zero-initialized ready counters for ``m_blocks`` M blocks.

    Returns None when the buffer would have to grow during graph capture.
    """
    from .kernels.mxfp4_moe_fused_decode import READY_STRIDE

    key = device.index
    buf = _READY.get(key)
    need = m_blocks * READY_STRIDE
    if buf is None or buf.numel() < need:
        if torch.cuda.is_current_stream_capturing():
            return None
        if buf is not None:
            _RETIRED.append(buf)
        buf = torch.zeros(
            max(need, _MIN_READY_BLOCKS * READY_STRIDE),
            dtype=torch.int32,
            device=device,
        )
        _READY[key] = buf
    return buf


def flydsl_mxfp4_moe_fused_decode(
    *,
    hidden_states,
    w1_u8,
    w1_scale_u8,
    w2_u8,
    w2_scale_u8,
    sorted_token_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    m_indices,
    inter_sorted_quant,
    inter_sorted_shuffled_scale,
    out,
    topk,
    NE,
    D_HIDDEN,
    D_INTER,
    BN1,
    BK1,
    use_nt1,
    prefetch_hidden,
    interleave,
    xcd_swizzle,
    act,
    situ_beta,
    situ_linear_beta,
    swiglu_limit,
    BN2,
    BK2,
    use_nt2,
    g2_bf16_lds,
    post_misched=False,
    poll_all_lanes=False,
    coherent_inter=True,
    stream=None,
):
    """Run GEMM1 and the atomic GEMM2 of a BM16 FP8-intermediate MXMOE in one launch.

    ``out`` must be zeroed (atomic epilogue), as for the two-launch path.
    Returns False, launching nothing, when the ready counters cannot be
    allocated (first use of a larger shape during graph capture).
    """
    from .kernels.mxfp4_gemm1 import gemm1_grid
    from .kernels.mxmoe_dispatcher import _active_m_blocks_upper_bound

    BM = 16
    stream = torch.cuda.current_stream() if stream is None else stream
    n_tokens = hidden_states.shape[0]
    max_sorted = sorted_token_ids.shape[0]
    max_m_blocks = (max_sorted + BM - 1) // BM
    ready = ready_counters(hidden_states.device, max_m_blocks)
    if ready is None:
        return False
    launch = _get_compiled_fused_decode(
        D_HIDDEN,
        D_INTER,
        NE,
        BN1,
        BK1,
        bool(use_nt1),
        bool(prefetch_hidden),
        bool(interleave),
        int(xcd_swizzle),
        act,
        float(situ_beta),
        float(situ_linear_beta),
        float(swiglu_limit),
        BN2,
        BK2,
        bool(use_nt2),
        g2_bf16_lds,
        bool(post_misched),
        bool(poll_all_lanes),
        bool(coherent_inter),
    )
    g1_slots = gemm1_grid(n_tokens, BM, NE=NE, TOPK=topk, INTER=D_INTER, BN=BN1)
    # GEMM2 slot ids keep the hardware XCD (slot % 8) of their launch index.
    g1_slots = (g1_slots + 7) // 8 * 8
    g2_m_blocks = min(
        max_m_blocks, _active_m_blocks_upper_bound(n_tokens, topk, NE, BM, BM)
    )
    grid = g1_slots + g2_m_blocks * (D_HIDDEN // BN2)
    _run_compiled(
        launch,
        hidden_states.data_ptr(),
        hidden_states.stride(0) * hidden_states.element_size(),
        hidden_states.data_ptr(),
        w1_u8.data_ptr(),
        w1_scale_u8.data_ptr(),
        sorted_expert_ids.data_ptr(),
        num_valid_ids.data_ptr(),
        m_indices.data_ptr(),
        sorted_token_ids.data_ptr(),
        sorted_weights.data_ptr(),
        inter_sorted_quant.data_ptr(),
        inter_sorted_shuffled_scale.data_ptr(),
        w2_u8.data_ptr(),
        w2_scale_u8.data_ptr(),
        out.data_ptr(),
        ready.data_ptr(),
        n_tokens,
        max_m_blocks,
        D_INTER,
        D_HIDDEN,
        g1_slots,
        grid,
        stream,
    )
    return True
