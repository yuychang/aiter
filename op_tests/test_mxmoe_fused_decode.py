# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""One-launch MXMOE decode (GEMM1 + GEMM2) against the served two-launch path.

Kimi-K3.1 routed experts on one TP8 rank: 896 experts, top-16, hidden 3584,
intermediate 384, MXFP4 weights with the gate/up-interleaved preshuffle, A8W4
SiTUv2. The fused kernel runs GEMM1 unchanged, so its FP8 intermediate and E8M0
scales must match the served GEMM1 to the bit; the output differs from the
served output only by the order of the bf16 atomic adds.
"""

import os

# Select the K3.1 A8W4 SiTUv2 tuned configs; read when aiter is imported.
os.environ.setdefault("AITER_SITUV2_A8W4", "1")
os.environ.setdefault("AITER_FLYDSL_FORCE", "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import functools  # noqa: E402
import itertools  # noqa: E402
import statistics  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

import aiter  # noqa: E402
import aiter.fused_moe as fm  # noqa: E402
from aiter import ActivationType, QuantType, dtypes  # noqa: E402
from aiter.jit.utils.chip_info import get_gfx_runtime  # noqa: E402
from aiter.moev2.reference.torch_moe import (  # noqa: E402
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.moev2.segments import mxmoe  # noqa: E402
from aiter.ops.flydsl.moe_common import GateMode  # noqa: E402
from aiter.ops.quant import per_1x32_f8_scale_f8_quant  # noqa: E402
from aiter.ops.shuffle import shuffle_scale, shuffle_weight  # noqa: E402
from aiter.test_common import benchmark, checkAllclose  # noqa: E402

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]

DIM, INTER, E, TOPK = 3584, 384, 896, 16
BETA, LINEAR_BETA = 4.0, 25.0
SENTINEL = 0x5A
# Larger than L2 (8 x 4 MB) plus MALL (256 MB): in serving, each layer's experts
# were evicted by the 60 other layers.
FLUSH_BYTES = 512 << 20
PAIRS, REPS = 10, 15


@functools.cache
def get_weights():
    """(reference, served) weights: logical [gate; up] MXFP4 and the K3.1 preshuffle."""
    torch.manual_seed(0)
    quant = aiter.get_torch_quant(QuantType.per_1x32)
    w13 = torch.randn((E, 2 * INTER, DIM), dtype=dtypes.bf16) / 16
    w13_q, w13_s = quant(w13, quant_dtype=dtypes.fp4x2)
    del w13
    w2 = torch.randn((E, DIM, INTER), dtype=dtypes.bf16) / 16
    w2_q, w2_s = quant(w2, quant_dtype=dtypes.fp4x2)
    del w2
    w13_q = w13_q.view(E, 2 * INTER, DIM // 2)
    w2_q = w2_q.view(E, DIM, INTER // 2)
    # Mxfp4MoEMethod.process_weights_after_loading, its SiTU branches.
    served = (
        shuffle_weight(w13_q, layout=(16, 16), is_guinterleave=True, gate_up=True),
        shuffle_scale(
            w13_s.view(E * 2 * INTER, -1),
            experts_cnt=E,
            is_guinterleave=True,
            gate_up=True,
        ),
        shuffle_weight(w2_q, layout=(16, 16), is_guinterleave=True, gate_up=False),
        shuffle_scale(
            w2_s.view(E * DIM, -1), experts_cnt=E, is_guinterleave=True, gate_up=False
        ),
    )
    served[0].is_shuffled = True
    served[2].is_shuffled = True
    torch.cuda.empty_cache()
    return (w13_q, w13_s, w2_q, w2_s), served


def make_routing(token, routing):
    gen = torch.Generator(device="cuda").manual_seed(1000 + token)
    x = torch.randn((token, DIM), dtype=dtypes.bf16, generator=gen)
    score = torch.randn((token, E), dtype=dtypes.bf16, generator=gen)
    if routing == "grouped":
        # Decode rows of one conversation share experts: groups of 3 rows prefer
        # one random 24-expert set, so experts receive several rows each.
        groups = (token + 2) // 3
        pref = torch.zeros((groups, E), dtype=dtypes.bf16)
        picks = torch.rand((groups, E), generator=gen).argsort(dim=1)[:, :24]
        pref.scatter_(1, picks, 4.0)
        score = score + pref.repeat_interleave(3, dim=0)[:token]
    topk_w, topk_ids = fm.fused_topk(x, score, TOPK, True)
    return x, topk_w, topk_ids


def run_torch(x, topk_w, topk_ids, ref_weights):
    """fp32 reference of the A8W4 path: MXFP8 activations, MXFP8 intermediate."""
    w13_q, w13_s, w2_q, w2_s = ref_weights
    a1, a1_scale = per_1x32_f8_scale_f8_quant(
        x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    inter = torch_moe_stage1(
        a1,
        w13_q,
        w2_q,
        topk_w,
        topk_ids,
        dtype=dtypes.bf16,
        activation=ActivationType.Situv2,
        quant_type=QuantType.per_1x32,
        a1_scale=a1_scale,
        w1_scale=w13_s,
        doweight=False,
        situ_beta=BETA,
        situ_linear_beta=LINEAR_BETA,
    )
    a2, a2_scale = per_1x32_f8_scale_f8_quant(
        inter, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    return torch_moe_stage2(
        a2.view(x.shape[0], TOPK, -1),
        w13_q,
        w2_q,
        topk_w,
        topk_ids,
        dtype=dtypes.bf16,
        quant_type=QuantType.per_1x32,
        w2_scale=w2_s,
        a2_scale=a2_scale,
        doweight=True,
    )


def run_fused_moe(x, topk_w, topk_ids, weights):
    """The model's call (sglang Mxfp4MoEMethod -> aiter.fused_moe, decode sizes)."""
    w13, w13_s, w2, w2_s = weights
    return fm.fused_moe(
        x,
        w13,
        w2,
        topk_w,
        topk_ids,
        w1_scale=w13_s,
        w2_scale=w2_s,
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Situv2,
        doweight_stage1=False,
        beta=BETA,
        linear_beta=LINEAR_BETA,
        gate_mode=GateMode.INTERLEAVE.value,
    )


@contextlib.contextmanager
def fused_decode_env(on):
    keys = ("AITER_MXMOE_FUSED_DECODE", "AITER_MXMOE_FUSED_DECODE_ROWS")
    saved = {k: os.environ.get(k) for k in keys}
    os.environ[keys[0]] = "1" if on else "0"
    os.environ[keys[1]] = "1-4096"
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def count_fused_dispatch():
    """Count fused_moe's calls into the one-launch kernel and their results."""
    calls = []
    orig = fm._mxfp4_fused_decode_fw

    def counted(*args, **kwargs):
        calls.append(orig(*args, **kwargs))
        return calls[-1]

    fm._mxfp4_fused_decode_fw = counted
    try:
        yield calls
    finally:
        fm._mxfp4_fused_decode_fw = orig


@contextlib.contextmanager
def sentinel_inter_buffers():
    """Fill every GEMM1 intermediate buffer with SENTINEL and record it."""
    recorded = []
    orig = mxmoe._mxfp4_stage1_inter_buffers

    def filled(*args, **kwargs):
        bufs = orig(*args, **kwargs)
        for buf in bufs:
            buf.view(torch.uint8).fill_(SENTINEL)
        recorded.append(bufs)
        return bufs

    mxmoe._mxfp4_stage1_inter_buffers = filled
    try:
        yield recorded
    finally:
        mxmoe._mxfp4_stage1_inter_buffers = orig


def capture_stages(x, topk_w, topk_ids, weights):
    """The served stage-1 and stage-2 calls, with their tuned kernels and buffers."""
    calls = []
    fm.kernel_bench_callable = calls
    try:
        with fused_decode_env(False):
            run_fused_moe(x, topk_w, topk_ids, weights)
    finally:
        fm.kernel_bench_callable = None
    stages = dict(calls)
    return stages["stage1"], stages["stage2"]


def served_kernels(s1, s2):
    """Stage 1 then stage 2 on its fresh intermediate, as fused_moe_2stages runs them."""
    a2, a2_scale = s1()
    return s2.func(a2, *s2.args[1:], **{**s2.keywords, "a2_scale": a2_scale})


def fused_kernel(s1, s2, moe_out, post_misched=False):
    k1, k2 = s1.keywords, s2.keywords
    return mxmoe._mxfp4_fused_decode_fw(
        *s1.args[:6],
        moe_out,
        s1.args[7],
        kernelName1=k1["kernelName1"],
        kernelName2=k2["kernelName2"],
        interleave=k1["interleave"],
        w1_scale=k1["w1_scale"],
        w2_scale=k2["w2_scale"],
        sorted_weights=k2["sorted_weights"],
        m_indices=k1.get("m_indices"),
        swiglu_limit=k1.get("swiglu_limit"),
        situ_beta=k1.get("situ_beta", 1.0),
        situ_linear_beta=k1.get("situ_linear_beta", 1.0),
        post_misched=post_misched,
    )


def graph_us(fn, flush):
    """(cold, hot) device us per call of fn under HIP graph replay.

    run_perftest cannot put a cache flush between graph-captured iterations,
    so this times graphs of PAIRS x (flush, fn) and of PAIRS x flush and takes
    the difference of their medians. Warm-up runs on the capture stream.
    """
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    def cold():
        flush.zero_()
        fn()

    graphs = {}
    for name, body in (("cold", cold), ("flush", flush.zero_), ("hot", fn)):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(PAIRS):
                body()
        graphs[name] = graph
    times = {name: [] for name in graphs}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for rep in range(REPS + 1):
        for name, graph in graphs.items():
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            if rep:  # the first replay uploads the graph
                times[name].append(start.elapsed_time(end) * 1e3 / PAIRS)
    del graphs
    med = {name: statistics.median(t) for name, t in times.items()}
    return med["cold"] - med["flush"], med["hot"]


def row_rel_err(out, ref):
    """Max over elements of |out - ref| / max |ref| of that row."""
    out, ref = out.to(dtypes.fp32), ref.to(dtypes.fp32)
    row_max = ref.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    return ((out - ref).abs() / row_max).max().item()


@benchmark()
def test_mxmoe_fused_decode(token, routing):
    ref_weights, weights = get_weights()
    x, topk_w, topk_ids = make_routing(token, routing)
    s1, s2 = capture_stages(x, topk_w, topk_ids, weights)
    assert s1.func is mxmoe._mxfp4_a4w4_stage1_fw, s1.func
    k1, k2 = s1.keywords["kernelName1"], s2.keywords["kernelName2"]
    assert mxmoe.mxfp4_fused_decode_supported(
        k1, k2, s1.keywords.get("native_scale_layout")
    ), f"served pair not fusable: {k1} / {k2}"
    bn1, bn2, poll = mxmoe.mxfp4_fused_decode_tuning()
    ret = {
        "gfx": get_gfx_runtime(),
        "experts": topk_ids.unique().numel(),
        "g1": k1.removeprefix("flydsl_mxmoe_g1_a8w4_"),
        "fused bn1/bn2/poll": f"{bn1 or 'tuned'}/{bn2 or 'tuned'}/{int(poll)}",
    }

    # The intermediate GEMM1 writes: served vs fused, in sentinel-filled buffers.
    variants = {"fused": False, "fused_pm": True}
    with sentinel_inter_buffers() as recorded:
        s1()
        for post_misched in variants.values():
            moe_out = torch.zeros((token, DIM), dtype=dtypes.bf16)
            assert fused_kernel(s1, s2, moe_out, post_misched)
    torch.cuda.synchronize()
    served_inter = recorded[0]
    payload = served_inter[0].view(torch.uint8)
    assert not torch.all(payload == SENTINEL), "served GEMM1 wrote nothing"
    for (name, _), inter in zip(variants.items(), recorded[1:]):
        for part, a, b in zip(("payload", "scale"), served_inter, inter):
            a, b = a.view(torch.uint8), b.view(torch.uint8)
            differ = (a != b).sum().item()
            assert differ == 0, f"{name}: {differ} intermediate {part} bytes differ"
        ret[f"{name} inter bitwise"] = True

    # Outputs: served (twice, for the atomic-order baseline), fused, reference.
    with fused_decode_env(False):
        served_a = run_fused_moe(x, topk_w, topk_ids, weights).clone()
        served_b = run_fused_moe(x, topk_w, topk_ids, weights).clone()
    with fused_decode_env(True), count_fused_dispatch() as calls:
        fused_out = run_fused_moe(x, topk_w, topk_ids, weights).clone()
    assert calls == [True], f"fused_moe did not take the one-launch path: {calls}"
    ref = run_torch(x, topk_w, topk_ids, ref_weights)

    # bf16 atomics in another order: a few ulps of the row's partial sums.
    diff = (fused_out.float() - served_a.float()).abs()
    row_max = served_a.float().abs().amax(dim=1, keepdim=True)
    bound = 2.0**-5 * row_max + 2.0**-6 * served_a.float().abs()
    assert torch.all(diff <= bound), "fused output outside the atomic-order bound"
    ret["fused-served max abs"] = diff.max().item()
    ret["fused-served max rel(row)"] = row_rel_err(fused_out, served_a)
    ret["served-served max abs"] = (served_a.float() - served_b.float()).abs().max().item()

    ref_err = {
        "served_moe": row_rel_err(served_a, ref),
        "fused_moe": row_rel_err(fused_out, ref),
    }
    assert ref_err["fused_moe"] <= 1.25 * ref_err["served_moe"] + 2.0**-8, ref_err

    flops = 6 * token * TOPK * DIM * INTER
    expert_bytes = (2 * INTER * DIM + DIM * INTER) * (1 / 2 + 1 / 32)
    nbytes = ret["experts"] * expert_bytes + 2 * token * DIM * x.element_size()
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8)
    fused_scratch = torch.zeros((token, DIM), dtype=dtypes.bf16)
    candidates = {
        # Each served stage alone; stage 2 reads the intermediate of the captured call.
        "served_s1": s1,
        "served_s2": s2,
        "served": lambda: served_kernels(s1, s2),
        "fused": lambda: fused_kernel(s1, s2, fused_scratch),
        "fused_pm": lambda: fused_kernel(s1, s2, fused_scratch, post_misched=True),
        "served_moe": lambda: run_fused_moe(x, topk_w, topk_ids, weights),
        "fused_moe": lambda: run_fused_moe(x, topk_w, topk_ids, weights),
    }
    for name, fn in candidates.items():
        with fused_decode_env(name == "fused_moe"):
            us, hot_us = graph_us(fn, flush)
        ret[f"{name} us"] = us
        ret[f"{name} hot us"] = hot_us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        if name in ref_err:
            ret[f"{name} err"] = ref_err[name]
            ret[f"{name} mismatch"] = checkAllclose(
                ref.float(),
                (served_a if name == "served_moe" else fused_out).float(),
                rtol=5e-2,
                atol=5e-2,
                msg=f"{name} vs torch, {token=} {routing}",
                printLog=False,
            )
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "MXMOE fused decode unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="one-launch MXMOE decode vs the served two-launch path (K3.1 TP8)",
    )
    parser.add_argument(
        "-t",
        "--token",
        type=int,
        nargs="*",
        default=[6, 12, 18, 24, 30, 36, 42, 48, 84, 96],
        help="decode rows (tokens)",
    )
    parser.add_argument(
        "-r",
        "--routing",
        nargs="*",
        default=["uniform", "grouped"],
        choices=["uniform", "grouped"],
        help="uniform: random scores; grouped: 3-row groups share 24 preferred experts",
    )
    args = parser.parse_args()
    df = pd.DataFrame(
        [
            test_mxmoe_fused_decode(token, routing)
            for routing, token in itertools.product(args.routing, args.token)
        ]
    )
    aiter.logger.info(
        "mxmoe fused decode summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
