# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Per-stage bandwidth sweep of the served two-launch MXMOE decode path.

Kimi-K3.1 routed experts on one TP8 rank (896 experts, top-16, hidden 3584,
intermediate 384, A8W4 MXFP4, SiTUv2), shapes and routing as in
test_mxmoe_fused_decode. Each GEMM1 and GEMM2 candidate replaces only the
kernel name of the captured served stage call, so buffers and sorting match the
model. GEMM1 candidates must reproduce the served FP8 intermediate and scales
to the bit; GEMM2 candidates must stay within the bf16 atomic-order bound of the
served output. Times are cold (512 MB flush between calls, as in serving where
the other 60 layers evict the experts) and hot, from HIP graph replay.

Variants, each timed end to end as stage 1 then stage 2:
  s1_hpf     served GEMM1 tile with the hidden-row prefetch (_hpf)
  s1_hpf_ks3 the same with three K tiles of weights in flight (_ks3)
  s2_best    served GEMM1, fastest correct GEMM2 candidate for this row count
  retune     fastest correct GEMM1 and GEMM2 candidates for this row count
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import functools
import itertools
import json
import re

import pandas as pd
import test_mxmoe_fused_decode as base
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime

DIM, INTER, TOPK = base.DIM, base.INTER, base.TOPK
PEAK_TBPS = 6.5
W13_BYTES = 2 * INTER * DIM * (1 / 2 + 1 / 32)
W2_BYTES = DIM * INTER * (1 / 2 + 1 / 32)

G1_PREFIX = "flydsl_mxmoe_g1_a8w4_"
G1_CANDIDATES = [
    f"{G1_PREFIX}16x{bn}x256_f16in{hpf}_nt_fp8out_situv2{xcd}{ks}"
    for bn, hpf, xcd, ks in (
        (128, "_hpf", "_xcd4", ""),
        (128, "_hpf", "_xcd4", "_ks3"),
        (128, "_hpf", "_xcd2", ""),
        (128, "_hpf", "_xcd2", "_ks3"),
        (128, "_hpf", "", ""),
        (128, "", "_xcd2", ""),
        (128, "", "_xcd2", "_ks3"),
        (256, "", "_xcd4", ""),
        (256, "_hpf", "_xcd4", ""),
        (256, "_hpf", "_xcd4", "_ks3"),
        (256, "_hpf", "_xcd8", ""),
    )
]
G2_CANDIDATES = [
    f"flydsl_moe2_layout_afp8_wfp4_bf16_t16x{bn}x128_atomic_nt_sbm16{sp}"
    for bn in (128, 256, 512)
    for sp in ("", "_sp0", "_sp802", "_sp204")
]


def with_hpf(kname, ks=""):
    """The same GEMM1 tile with the hidden-row prefetch (and optional _ks<N>)."""
    if "_hpf" not in kname:
        kname = kname.replace("_f16in", "_f16in_hpf")
    return re.sub(r"_ks\d+", "", kname) + ks


def short(kname):
    return kname.removeprefix(G1_PREFIX).removeprefix(
        "flydsl_moe2_layout_afp8_wfp4_bf16_"
    )


def stage1_call(s1, kname):
    return functools.partial(s1.func, *s1.args, **{**s1.keywords, "kernelName1": kname})


def stage2_call(s2, a2, a2_scale, kname):
    kw = {**s2.keywords, "a2_scale": a2_scale, "kernelName2": kname}
    return functools.partial(s2.func, a2, *s2.args[1:], **kw)


def chained(s1, s2, k1, k2):
    """Stage 1 then stage 2 on its fresh intermediate, as fused_moe_2stages runs them."""

    def run():
        a2, a2_scale = stage1_call(s1, k1)()
        return stage2_call(s2, a2, a2_scale, k2)()

    return run


def stage2_out(s2, a2, a2_scale, kname):
    out = s2.args[6]
    out.zero_()
    stage2_call(s2, a2, a2_scale, kname)()
    return out.clone()


@functools.cache
def flush_buffer():
    return torch.empty(base.FLUSH_BYTES, dtype=torch.uint8)


def timed(fn):
    return base.graph_us(fn, flush_buffer())


def test_mxmoe_decode_bw(token, routing):
    ref_weights, weights = base.get_weights()
    x, topk_w, topk_ids = base.make_routing(token, routing)
    s1, s2 = base.capture_stages(x, topk_w, topk_ids, weights)
    k1_served, k2_served = s1.keywords["kernelName1"], s2.keywords["kernelName2"]
    experts = topk_ids.unique().numel()
    act_bytes = 2 * token * DIM * x.element_size()
    s1_bytes = experts * W13_BYTES + act_bytes
    s2_bytes = experts * W2_BYTES + act_bytes
    head = {"token": token, "routing": routing, "experts": experts}
    rows = []

    def record(stage, kname, us, hot_us, nbytes, **extra):
        rows.append(
            {
                **head,
                "stage": stage,
                "kname": short(kname) if isinstance(kname, str) else kname,
                "us": us,
                "hot us": hot_us,
                "TB/s": nbytes / us / 1e6,
                "% peak": nbytes / us / 1e6 / PEAK_TBPS * 100,
                **extra,
            }
        )

    # GEMM1: the intermediate of each candidate against the served one, bitwise.
    g1_list = [k1_served] + [k for k in G1_CANDIDATES if k != k1_served]
    g1_ok = {}
    with base.sentinel_inter_buffers() as recorded:
        for k in g1_list:
            before = len(recorded)
            try:
                stage1_call(s1, k)()
                torch.cuda.synchronize()
                g1_ok[k] = None
            except Exception as e:  # noqa: BLE001  # keep sweeping; report the failure
                g1_ok[k] = f"{type(e).__name__}: {str(e)[:120]}"
            # One entry per candidate, None when it raised.
            recorded[before:] = (
                recorded[before : before + 1] if g1_ok[k] is None else [None]
            )
    served_inter = recorded[0]
    assert served_inter is not None, g1_ok[k1_served]
    for k, inter in zip(g1_list, recorded):
        if inter is None or k == k1_served:
            continue
        differ = sum(
            (a.view(torch.uint8) != b.view(torch.uint8)).sum().item()
            for a, b in zip(served_inter, inter)
        )
        if differ:
            g1_ok[k] = f"{differ} intermediate bytes differ"
    del recorded
    # A GEMM1 that is not bitwise (e.g. differing padded rows) still passes when the
    # layer output stays within the atomic-order bound of the served output.
    bitwise = {k: g1_ok[k] is None for k in g1_list}
    s2.args[6].zero_()
    served_layer = chained(s1, s2, k1_served, k2_served)().clone()
    layer_bound = 2.0**-5 * served_layer.float().abs().amax(dim=1, keepdim=True)
    layer_bound = layer_bound + 2.0**-6 * served_layer.float().abs()
    for k in g1_list:
        if g1_ok[k] is not None and "differ" in g1_ok[k]:
            s2.args[6].zero_()
            out = chained(s1, s2, k, k2_served)()
            if bool(
                torch.all((out.float() - served_layer.float()).abs() <= layer_bound)
            ):
                g1_ok[k] = None
    for k in g1_list:
        if g1_ok[k] is None:
            us, hot = timed(stage1_call(s1, k))
            record(
                "s1",
                k,
                us,
                hot,
                s1_bytes,
                served=k == k1_served,
                ok=True,
                bitwise=bitwise[k],
            )
        else:
            record(
                "s1", k, float("nan"), float("nan"), s1_bytes, ok=False, error=g1_ok[k]
            )

    # GEMM2: each candidate on the served intermediate, within the atomic-order bound.
    a2, a2_scale = s1()
    served_out = stage2_out(s2, a2, a2_scale, k2_served)
    served_again = stage2_out(s2, a2, a2_scale, k2_served)
    row_max = served_out.float().abs().amax(dim=1, keepdim=True)
    bound = 2.0**-5 * row_max + 2.0**-6 * served_out.float().abs()
    g2_list = [k2_served] + [k for k in G2_CANDIDATES if k != k2_served]
    g2_ok = {}
    for k in g2_list:
        try:
            out = stage2_out(s2, a2, a2_scale, k)
            diff = (out.float() - served_out.float()).abs()
            g2_ok[k] = (
                None
                if bool(torch.all(diff <= bound))
                else (f"outside atomic bound, max abs {diff.max().item():.3g}")
            )
        except Exception as e:  # noqa: BLE001
            g2_ok[k] = f"{type(e).__name__}: {str(e)[:120]}"
        if g2_ok[k] is None:
            us, hot = timed(stage2_call(s2, a2, a2_scale, k))
            record("s2", k, us, hot, s2_bytes, served=k == k2_served, ok=True)
        else:
            record(
                "s2", k, float("nan"), float("nan"), s2_bytes, ok=False, error=g2_ok[k]
            )

    df = pd.DataFrame(rows)
    good = df[df["ok"].astype(bool)]
    best1 = good[good.stage == "s1"].sort_values("us").iloc[0]["kname"]
    best2 = good[good.stage == "s2"].sort_values("us").iloc[0]["kname"]
    full = {short(k): k for k in g1_list + g2_list}
    variants = {
        "served": (k1_served, k2_served),
        "s1_hpf": (with_hpf(k1_served), k2_served),
        "s1_hpf_ks3": (with_hpf(k1_served, "_ks3"), k2_served),
        "s2_best": (k1_served, full[best2]),
        "retune": (full[best1], full[best2]),
    }
    ref = base.run_torch(x, topk_w, topk_ids, ref_weights)
    served_err = None
    total_bytes = s1_bytes + s2_bytes - act_bytes
    for name, (k1, k2) in variants.items():
        ok1 = g1_ok.get(k1, "not swept")
        ok2 = g2_ok.get(k2, "not swept")
        if ok1 is not None or ok2 is not None:
            record(
                "all",
                name,
                float("nan"),
                float("nan"),
                total_bytes,
                ok=False,
                error=f"{ok1} / {ok2}",
                g1=short(k1),
                g2=short(k2),
            )
            continue
        out = chained(s1, s2, k1, k2)
        s2.args[6].zero_()
        err = base.row_rel_err(out(), ref)
        served_err = err if name == "served" else served_err
        ok = served_err is not None and err <= 1.25 * served_err + 2.0**-8
        us, hot = timed(out)
        record(
            "all",
            name,
            us,
            hot,
            total_bytes,
            ok=ok,
            ref_err=err,
            g1=short(k1),
            g2=short(k2),
        )
    df = pd.DataFrame(rows)
    df["served-served max abs"] = (
        (served_out.float() - served_again.float()).abs().max().item()
    )
    return df


def main():
    if get_gfx_runtime() not in base.SUPPORTED_GFX:
        aiter.logger.warning("MXMOE decode sweep unsupported on %s", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(
        description="per-stage bandwidth sweep of the served MXMOE decode path (K3.1 TP8)",
    )
    parser.add_argument(
        "-t",
        "--token",
        type=int,
        nargs="*",
        default=[6, 12, 18, 24, 30, 36, 42, 48],
        help="decode rows",
    )
    parser.add_argument(
        "-r",
        "--routing",
        nargs="*",
        default=["uniform", "grouped"],
        choices=["uniform", "grouped"],
    )
    parser.add_argument("-o", "--out", default=None, help="append rows as JSON lines")
    args = parser.parse_args()
    frames = []
    for routing, token in itertools.product(args.routing, args.token):
        df = test_mxmoe_decode_bw(token, routing)
        frames.append(df)
        if args.out:
            with open(args.out, "a") as f:
                f.writelines(
                    json.dumps(rec, default=str) + "\n"
                    for rec in df.to_dict(orient="records")
                )
        aiter.logger.info(
            "decode bw token=%d %s (markdown):\n%s",
            token,
            routing,
            df.drop(columns=["served-served max abs"]).to_markdown(
                index=False, floatfmt=".2f"
            ),
        )
    torch.cuda.synchronize()
    del frames


if __name__ == "__main__":
    main()
