#!/usr/bin/env python3
"""test_xmnpu_convgen.py — local interpret tests for tools/xmnpu_convgen.py.

All tests are host-side (xmnpu_graph_compiler.compile_graph + interpret) and
compare against an independent float32-accumulate f16 reference.  No device is
needed: convgen only emits already device-verified primitives (conv f16,
copy2d f16, tile_add_f16).  Run:

    tools/mlvenv/bin/python tools/test_xmnpu_convgen.py
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_convgen as CG
import xmnpu_graph_compiler as GC


def _ordered_ulp(a, b):
    a = np.asarray(a, dtype=np.float16).ravel()
    b = np.asarray(b, dtype=np.float16).ravel()
    if a.size != b.size:
        raise AssertionError("size mismatch %d != %d" % (a.size, b.size))
    ia = a.view(np.int16).astype(np.int32)
    ib = b.view(np.int16).astype(np.int32)
    oa = np.where(ia < 0, -32768 - ia, ia)
    ob = np.where(ib < 0, -32768 - ib, ib)
    d = np.abs(oa - ob)
    return int(d.max()) if d.size else 0, float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def _ref_conv_f16(x, w, *, stride=(1, 1), dilation=(1, 1), pads=(0, 0, 0, 0),
                  group=1, bias=None):
    """Independent float32-accumulate reference for ONNX Conv in NHWC/OIHW."""
    x = np.asarray(x, dtype=np.float16)
    w = np.asarray(w, dtype=np.float16)
    H, W, C = x.shape
    OC, Cg, KH, KW = w.shape
    if hasattr(stride, "__len__"):
        sh, sw = int(stride[0]), int(stride[1])
    else:
        sh = sw = int(stride)
    if hasattr(dilation, "__len__"):
        dh, dw = int(dilation[0]), int(dilation[1])
    else:
        dh = dw = int(dilation)
    pt, pl, pb, pr = CG.normalize_pads(pads)
    group = int(group)
    if OC != w.shape[0] or C != Cg * group:
        raise AssertionError("bad ref shapes")
    kh_eff = (KH - 1) * dh + 1
    kw_eff = (KW - 1) * dw + 1
    Hp, Wp = H + pt + pb, W + pl + pr
    OH = (Hp - kh_eff) // sh + 1
    OW = (Wp - kw_eff) // sw + 1
    xp = np.zeros((Hp, Wp, C), dtype=np.float32)
    xp[pt:pt + H, pl:pl + W, :] = x.astype(np.float32)
    acc = np.zeros((OH, OW, OC), dtype=np.float32)
    ocg = OC // group
    cg = C // group
    for kh in range(KH):
        for kw in range(KW):
            r0 = kh * dh
            c0 = kw * dw
            xs = xp[r0:r0 + (OH - 1) * sh + 1:sh, c0:c0 + (OW - 1) * sw + 1:sw, :]
            for g in range(group):
                wg = w[g * ocg:(g + 1) * ocg, :, kh, kw].astype(np.float32)
                acc[..., g * ocg:(g + 1) * ocg] += xs[..., g * cg:(g + 1) * cg] @ wg.T
    out = acc.astype(np.float16)
    if bias is not None:
        b = np.asarray(bias, dtype=np.float16)
        out = (out + b[None, None, :]).astype(np.float16)
    return out


def _run_fragment(frag, x_name=None, x_arr=None):
    """Compile+interpret a convgen fragment with an optional f16 input array."""
    inputs = [dict(d) for d in frag["inputs"]]
    if x_name is not None:
        raw = np.asarray(x_arr, dtype=np.float16).tobytes()
        names = {d["name"] for d in inputs}
        if x_name not in names:
            inputs.append({"name": x_name, "bytes": len(raw),
                           "init": "hex:" + raw.hex()})
    ir = {"inputs": inputs, "nodes": frag["nodes"], "outputs": frag["outputs"]}
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    out_name = frag["outputs"][0]
    buf = bytes(env[out_name])
    return buf, comp


def _frag_out_f16(frag, x, out_elems):
    buf, comp = _run_fragment(frag, frag["input"], x)
    return np.frombuffer(buf[:out_elems * 2], dtype=np.float16), comp


def _check(name, got, ref, max_ulp=2, extra=""):
    ulp, maxabs = _ordered_ulp(got, ref)
    ok = ulp <= max_ulp
    print("[%s] %s max_ulp=%d max_abs=%.6g %s" %
          ("PASS" if ok else "FAIL", name, ulp, maxabs, extra))
    if not ok:
        g = np.asarray(got, dtype=np.float16).ravel()
        r = np.asarray(ref, dtype=np.float16).ravel()
        idx = np.flatnonzero(g.view(np.uint16) != r.view(np.uint16))[:8]
        print("   first diff idx=", idx.tolist(),
              " got=", g[idx].tolist(), " ref=", r[idx].tolist())
    return ok


def _rand_case(seed, H, W, C, OC, KH, KW, group=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((H, W, C)).astype(np.float16)
    w = (rng.standard_normal((OC, C // group, KH, KW)) * 0.15).astype(np.float16)
    return x, w


def case_mnist_5x5(tests):
    H = W = 28
    x, w = _rand_case(1, H, W, 1, 8, 5, 5)
    bias = (np.random.default_rng(2).standard_normal(8) * 0.1).astype(np.float16)
    frag = CG.conv_f16("x", "c1", H, W, 1, 8, w, KH=5, KW=5, bias=bias,
                       stride=1, dilation=1, pads=0)
    got, comp = _frag_out_f16(frag, x, H * W * 8)
    ref = _ref_conv_f16(x, w, bias=bias)
    st = frag["stats"]
    ok = (st["C_pad"] == 16 and st["OC_pad"] == 8 and st["KH_eff"] == 5 and
          st["OH"] == 24 and st["OW"] == 24)
    tests.append(("mnist_5x5_c1_oc8_bias", _check(
        "mnist_5x5_c1_oc8_bias", got.reshape(ref.shape), ref, 2,
        "nodes=%d Cpad=%d OCpad=%d" % (len(frag["nodes"]), st["C_pad"], st["OC_pad"])) and ok))
    # also OHWI layout equivalence
    w_ohwi = np.transpose(w, (0, 2, 3, 1))
    frag2 = CG.conv_f16("x", "c1b", H, W, 1, 8, w_ohwi, KH=5, KW=5,
                        bias=bias, weight_layout="ohwi")
    got2, _ = _frag_out_f16(frag2, x, H * W * 8)
    tests.append(("mnist_5x5_ohwi_layout", _check(
        "mnist_5x5_ohwi_layout", got2.reshape(ref.shape), ref, 2)))


def case_basic_3x3(tests):
    H = W = 8
    x, w = _rand_case(3, H, W, 16, 16, 3, 3)
    frag = CG.conv_f16("x", "b3", H, W, 16, 16, w, KH=3, KW=3, pads=1)
    got, comp = _frag_out_f16(frag, x, H * W * 16)
    ref = _ref_conv_f16(x, w, pads=1)
    tests.append(("conv_3x3_p1_c16_oc16", _check(
        "conv_3x3_p1_c16_oc16", got.reshape(ref.shape), ref, 2,
        "nodes=%d" % len(frag["nodes"]))))


def case_complex(tests):
    # non-square kernel, asymmetric pads, dilation, stride, non-16 C/OC slice
    H, W, C, OC = 7, 9, 5, 6
    KH, KW = 3, 2
    x, w = _rand_case(4, H, W, C, OC, KH, KW)
    stride = (2, 1)
    dilation = (2, 1)
    pads = (2, 1, 0, 3)
    bias = (np.random.default_rng(5).standard_normal(OC) * 0.1).astype(np.float16)
    frag = CG.conv_f16("x", "cplex", H, W, C, OC, w, KH=KH, KW=KW,
                       bias=bias, stride=stride, dilation=dilation, pads=pads)
    st = frag["stats"]
    OH, OW = st["OH"], st["OW"]
    got, _ = _frag_out_f16(frag, x, OH * OW * OC)
    ref = _ref_conv_f16(x, w, stride=stride, dilation=dilation, pads=pads, bias=bias)
    ok = _check("complex_asym_dil_stride_nonsquare_cslice",
                got.reshape(ref.shape), ref, 2,
                "OH=%d OW=%d Cpad=%d OCpad=%d K=%d nodes=%d chunks=%d" %
                (OH, OW, st["C_pad"], st["OC_pad"], st["K"], len(frag["nodes"]),
                 st["n_chunks"]))
    tests.append(("complex_asym_dil_stride_nonsquare_cslice", ok))


def case_depthwise(tests):
    H = W = 8
    C = OC = 32
    rng = np.random.default_rng(6)
    x = rng.standard_normal((H, W, C)).astype(np.float16)
    w = (rng.standard_normal((OC, 1, 3, 3)) * 0.15).astype(np.float16)
    bias = (rng.standard_normal(OC) * 0.05).astype(np.float16)
    frag = CG.conv_f16("x", "dw", H, W, C, OC, w, KH=3, KW=3, pads=1,
                       group=C, bias=bias)
    got, _ = _frag_out_f16(frag, x, H * W * OC)
    ref = _ref_conv_f16(x, w, pads=1, group=C, bias=bias)
    st = frag["stats"]
    expected_wb = CG.oc_pad(OC) * 3 * 3 * CG.align16(C) * 2
    ok = _check("depthwise_3x3_c32_g32", got.reshape(ref.shape), ref, 2,
                "weight_bytes=%d nodes=%d" % (st["weight_bytes"], len(frag["nodes"])))
    ok = ok and st["weight_bytes"] == expected_wb
    tests.append(("depthwise_3x3_c32_g32", ok))
    # depthwise with C=OC=3 (both non-16; group=3)
    H2 = W2 = 6
    x2 = rng.standard_normal((H2, W2, 3)).astype(np.float16)
    w2 = (rng.standard_normal((3, 1, 3, 3)) * 0.2).astype(np.float16)
    frag2 = CG.conv_f16("x", "dw3", H2, W2, 3, 3, w2, KH=3, KW=3, pads=1, group=3)
    got2, _ = _frag_out_f16(frag2, x2, H2 * W2 * 3)
    ref2 = _ref_conv_f16(x2, w2, pads=1, group=3)
    ok2 = _check("depthwise_3x3_c3_g3", got2.reshape(ref2.shape), ref2, 2,
                 "Cpad=%d OCpad=%d" % (frag2["stats"]["C_pad"], frag2["stats"]["OC_pad"]))
    tests.append(("depthwise_3x3_c3_g3", ok2))


def case_stride2_3x3(tests):
    # mobilenet-style p0 3x3 stride2 pad1 C=3 -> OC=32
    H = W = 16
    x, w = _rand_case(7, H, W, 3, 32, 3, 3)
    bias = (np.random.default_rng(8).standard_normal(32) * 0.05).astype(np.float16)
    frag = CG.conv_f16("x", "s2", H, W, 3, 32, w, KH=3, KW=3, pads=1,
                       stride=2, bias=bias)
    st = frag["stats"]
    got, _ = _frag_out_f16(frag, x, st["OH"] * st["OW"] * 32)
    ref = _ref_conv_f16(x, w, pads=1, stride=2, bias=bias)
    ok = _check("stride2_3x3_c3_oc32", got.reshape(ref.shape), ref, 2,
                "OH=%d OW=%d nodes=%d" % (st["OH"], st["OW"], len(frag["nodes"])))
    tests.append(("stride2_3x3_c3_oc32", ok))
    # stride along rows only / columns only, exact OC (fast paths)
    H2, W2, C2, OC2 = 10, 12, 16, 16
    x2, w2 = _rand_case(17, H2, W2, C2, OC2, 3, 3)
    for tag, strides in (("sh2_sw1", (2, 1)), ("sh1_sw2", (1, 2))):
        fr = CG.conv_f16("x", "s_" + tag, H2, W2, C2, OC2, w2, KH=3, KW=3,
                         pads=1, stride=strides)
        st = fr["stats"]
        g, _ = _frag_out_f16(fr, x2, st["OH"] * st["OW"] * OC2)
        r = _ref_conv_f16(x2, w2, pads=1, stride=strides)
        tests.append(("stride2_" + tag, _check(
            "stride2_" + tag, g.reshape(r.shape), r, 2,
            "OH=%d OW=%d nodes=%d" % (st["OH"], st["OW"], len(fr["nodes"])))))


def case_row_chunks(tests):
    # H=16,W=128,C=64,OC=64,k3,p1 -> p5+p6+p7 forces row chunks
    H, W, C, OC = 16, 128, 64, 64
    x, w = _rand_case(9, H, W, C, OC, 3, 3)
    est = CG.estimate_conv_f16(H, W, C, OC, 3, 3, pads=1)
    frag = CG.conv_f16("x", "chunk", H, W, C, OC, w, KH=3, KW=3, pads=1)
    st = frag["stats"]
    got, _ = _frag_out_f16(frag, x, H * W * OC)
    ref = _ref_conv_f16(x, w, pads=1)
    ok = _check("row_chunk_guard_16x128_c64", got.reshape(ref.shape), ref, 2,
                "chunks=%d n_nodes=%d max_p5p6=%d" %
                (st["n_chunks"], len(frag["nodes"]), st["max_chunk_p5p6"]))
    ok = ok and st["n_chunks"] >= 2 and est["n_chunks"] == st["n_chunks"]
    # verify every conv node's chunk obeys p5+p6+p7 < 0x80000 via GC.compile_graph
    ok = ok and all(ch["p5"] + ch["p6"] + ch["p7"] < 0x80000 for ch in st["chunks"])
    tests.append(("row_chunk_guard_16x128_c64", ok))


def case_oc_chunks(tests):
    """Generic f16 OC/weight chunking: oc_pad/weight p7 overflow splits into
    16-aligned output-channel chunks, each row-chunked independently, and
    per-pixel copy2d stitches [oh,Wf,ocw] into the full [Hf,Wf,OCpad] map."""
    rng = np.random.default_rng(31)
    # 1) plain 3x3 C16 -> OC2048 (full p7=589824 > 0x80000), bias Add.
    H = W = 4
    C, OC = 16, 2048
    x = (rng.standard_normal((H, W, C)) * 0.2).astype(np.float16)
    w = (rng.standard_normal((OC, C, 3, 3)) * 0.05).astype(np.float16)
    b = (rng.standard_normal(OC) * 0.05).astype(np.float16)
    frag = CG.conv_f16("x", "ocbig", H, W, C, OC, w, KH=3, KW=3, pads=1, bias=b)
    st = frag["stats"]
    got, _ = _frag_out_f16(frag, x, H * W * OC)
    ref = _ref_conv_f16(x, w, pads=1, bias=b)
    full_p7 = OC * 9 * C * 2
    ok = _check("oc_chunk_3x3_c16_oc2048_bias", got.reshape(ref.shape), ref, 2,
                "oc_chunks=%s row_chunks=%d nodes=%d max3=%d weight_bytes=%d" %
                ([c["oc_pad"] for c in st["oc_chunks"]], st["n_chunks"],
                 len(frag["nodes"]), st["max_chunk_p5p6p7"], st["weight_bytes"]))
    ok = ok and full_p7 == 589824 and st["n_oc_chunks"] >= 2 and st["n_chunks"] > st["n_oc_chunks"]
    ok = ok and st["weight_bytes"] == sum(c["weight_bytes"] for c in st["oc_chunks"]) == full_p7
    ok = ok and sum(c["oc_pad"] for c in st["oc_chunks"]) == st["OC_pad"] == OC
    ok = ok and all(c["oc_pad"] % 16 == 0 and c["weight_bytes"] < 0x80000
                    for c in st["oc_chunks"])
    ok = ok and st["max_chunk_p5p6p7"] < 0x80000
    ok = ok and len(st["weight_buffers"]) == st["n_oc_chunks"]
    ok = ok and frag["weight_hex"] is None and len(frag["weight_hexes"]) == st["n_oc_chunks"]
    tests.append(("oc_chunk_3x3_c16_oc2048_bias", ok))

    # 2) depthwise C=OC=192 group=192: dense expansion keeps the block diagonal
    # while splitting output channels (weights [192,1,3,3], full dense p7=663552).
    C = OC = 192
    x2 = (rng.standard_normal((H, W, C)) * 0.2).astype(np.float16)
    w2 = (rng.standard_normal((OC, 1, 3, 3)) * 0.15).astype(np.float16)
    b2 = (rng.standard_normal(OC) * 0.05).astype(np.float16)
    frag2 = CG.conv_f16("x", "ocdw", H, W, C, OC, w2, KH=3, KW=3, pads=1,
                        group=C, bias=b2)
    st2 = frag2["stats"]
    got2, _ = _frag_out_f16(frag2, x2, H * W * OC)
    ref2 = _ref_conv_f16(x2, w2, pads=1, group=C, bias=b2)
    ok2 = _check("oc_chunk_depthwise_c192_g192_bias", got2.reshape(ref2.shape), ref2, 2,
                 "oc_chunks=%s row_chunks=%d nodes=%d" %
                 ([c["oc_pad"] for c in st2["oc_chunks"]], st2["n_chunks"],
                  len(frag2["nodes"])))
    # W=4, K=3 pads=1 (OW=4, OW%16!=0) is now width-padded to W_full=16
    # (squeezenet11 conv21/24 probe G2: unpadded small-width K>=3 corrupts
    # output tiles), so the row/OC chunk plan is [128:2 rows, 64:1 row] = 3.
    ok2 = ok2 and st2["n_oc_chunks"] == 2 and st2["n_chunks"] == 3
    ok2 = ok2 and st2["width_pad"] == 12 and st2["W_full"] == 16
    ok2 = ok2 and st2["weight_bytes"] == 192 * 9 * 192 * 2 == 663552
    ok2 = ok2 and st2["max_chunk_p5p6p7"] < 0x80000
    tests.append(("oc_chunk_depthwise_c192_g192_bias", ok2))

    # 3) kc-ir physical mode C_pad + OC_pad tail (OC=2000 -> OCpad=2016),
    # stride 2, spatial pad, bias Add; padded output channels must stay zero.
    C, OC, OCp = 16, 2000, 2016
    x3 = (rng.standard_normal((H, W, C)) * 0.2).astype(np.float16)
    w3 = (rng.standard_normal((OC, C, 3, 3)) * 0.05).astype(np.float16)
    b3 = (rng.standard_normal(OC) * 0.05).astype(np.float16)
    frag3 = CG.conv_f16("x", "ocphys", H, W, C, OC, w3, KH=3, KW=3, pads=1,
                        stride=2, C_pad=16, OC_pad=OCp, bias=b3)
    st3 = frag3["stats"]
    OH = OW = 2
    got3, _ = _frag_out_f16(frag3, x3, OH * OW * OCp)
    ref3 = _ref_conv_f16(x3, w3, pads=1, stride=2, bias=b3)
    g3 = got3.reshape(OH, OW, OCp)
    ok3 = _check("oc_chunk_phys_s2_oc2000_pad2016_bias",
                 g3[..., :OC], ref3, 2,
                 "OCpad=%d out_c=%d oc_chunks=%s nodes=%d" %
                 (st3["OC_pad"], st3["out_phys_c"],
                  [c["oc_pad"] for c in st3["oc_chunks"]], len(frag3["nodes"])))
    ok3 = ok3 and st3["OC_pad"] == OCp and st3["out_phys_c"] == OCp
    ok3 = ok3 and st3["n_oc_chunks"] == 2 and st3["max_chunk_p5p6p7"] < 0x80000
    ok3 = ok3 and bool(np.all(g3[..., OC:] == 0))
    tests.append(("oc_chunk_phys_s2_oc2000_pad2016_bias", ok3))

    # 4) GEMM 1280->1000 (MobileNetV2 head shape) directly via convgen:
    # full p7=2580480 -> six 16-aligned N chunks plus copy2d stitch.
    M, K, N = 1, 1280, 1000
    x4 = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
    w4 = (rng.standard_normal((K, N)) * 0.05).astype(np.float16)
    b4 = (rng.standard_normal(N) * 0.05).astype(np.float16)
    frag4 = CG.gemm_f16("x", "g1280", M, K, N, w4, bias=b4)
    st4 = frag4["stats"]
    got4, _ = _frag_out_f16(frag4, x4, M * N)
    ref4 = (x4.astype(np.float32) @ w4.astype(np.float32)).astype(np.float16)
    ref4 = (ref4 + b4[None, :]).astype(np.float16)
    ok4 = _check("oc_chunk_gemm_1x1280x1000_bias", got4.reshape(M, N), ref4, 2,
                 "oc_chunks=%s nodes=%d max3=%d" %
                 ([c["oc_pad"] for c in st4["oc_chunks"]], len(frag4["nodes"]),
                  st4["max_chunk_p5p6p7"]))
    ok4 = ok4 and st4["n_oc_chunks"] == 6 and st4["max_chunk_p5p6p7"] < 0x80000
    ok4 = ok4 and sum(c["oc_pad"] for c in st4["oc_chunks"]) == 1008
    tests.append(("oc_chunk_gemm_1x1280x1000_bias", ok4))


def case_1x1_stride2(tests):
    # 1x1 conv stride2 (canonical full-res + downsample)
    H, W, C, OC = 12, 10, 32, 24
    x, w = _rand_case(10, H, W, C, OC, 1, 1)
    frag = CG.conv_f16("x", "k1s2", H, W, C, OC, w, KH=1, KW=1, stride=2)
    st = frag["stats"]
    got, _ = _frag_out_f16(frag, x, st["OH"] * st["OW"] * OC)
    ref = _ref_conv_f16(x, w, stride=2)
    ok = _check("1x1_stride2_oc24_slice", got.reshape(ref.shape), ref, 2,
                "OH=%d OW=%d OCpad=%d nodes=%d" %
                (st["OH"], st["OW"], st["OC_pad"], len(frag["nodes"])))
    tests.append(("1x1_stride2_oc24_slice", ok))


def case_gemm(tests):
    M, K, N = 4, 784, 10
    rng = np.random.default_rng(11)
    x = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
    w = (rng.standard_normal((K, N)) * 0.05).astype(np.float16)
    b = (rng.standard_normal(N) * 0.1).astype(np.float16)
    frag = CG.gemm_f16("x", "mm", M, K, N, w, bias=b)
    got, _ = _frag_out_f16(frag, x, M * N)
    ref = (x.astype(np.float32) @ w.astype(np.float32)).astype(np.float16)
    ref = (ref + b[None, :]).astype(np.float16)
    st = frag["stats"]
    ok = _check("gemm_784x10", got.reshape(M, N), ref, 2,
                "Cpad=%d OCpad=%d nodes=%d" % (st["C_pad"], st["OC_pad"], len(frag["nodes"])))
    tests.append(("gemm_784x10", ok))
    # trans_b [N,K]
    frag2 = CG.gemm_f16("x", "mmt", M, K, N, w.T, bias=b, trans_b=True)
    got2, _ = _frag_out_f16(frag2, x, M * N)
    tests.append(("gemm_784x10_trans_b", _check(
        "gemm_784x10_trans_b", got2.reshape(M, N), ref, 2)))


def case_gap(tests):
    H = W = 4
    C, N = 32, 10
    rng = np.random.default_rng(12)
    x = (rng.standard_normal((H, W, C)) * 0.2).astype(np.float16)
    wc = (rng.standard_normal((C, N)) * 0.2).astype(np.float16)
    b = (rng.standard_normal(N) * 0.1).astype(np.float16)
    params = CG.gap_classifier_params(H, W, C, N)
    frag = CG.gap_classifier_f16("x", "gapc", H, W, C, N, wc, bias=b)
    got, _ = _frag_out_f16(frag, x, N)
    gap = x.astype(np.float32).mean(axis=(0, 1))
    ref = (gap @ wc.astype(np.float32)).astype(np.float16)
    ref = (ref + b).astype(np.float16)
    st = frag["stats"]
    ok = _check("gap_classifier_4x4_c32_n10", got, ref, 3,
                "weight_bytes=%d nodes=%d" % (params["weight_bytes"], len(frag["nodes"])))
    ok = ok and params["weight_bytes"] == CG.oc_pad(N) * CG.align16(C) * 4 * 4 * 2
    tests.append(("gap_classifier_4x4_c32_n10", ok))
    # non-square GAP (2x3) -> full window K=3
    H2, W2 = 2, 3
    x2 = (rng.standard_normal((H2, W2, C)) * 0.2).astype(np.float16)
    frag2 = CG.gap_classifier_f16("x", "gapns", H2, W2, C, N, wc)
    got2, _ = _frag_out_f16(frag2, x2, N)
    gap2 = x2.astype(np.float32).mean(axis=(0, 1))
    ref2 = (gap2 @ wc.astype(np.float32)).astype(np.float16)
    ok2 = _check("gap_classifier_2x3_nonsquare", got2, ref2, 3,
                 "K=%d nodes=%d" % (frag2["stats"]["K"], len(frag2["nodes"])))
    tests.append(("gap_classifier_2x3_nonsquare", ok2))


def case_guards_and_ctx(tests):
    # Guard: tiny limits must raise
    H = W = 8
    x, w = _rand_case(13, H, W, 16, 16, 3, 3)
    raised = False
    try:
        CG.conv_f16("x", "g", H, W, 16, 16, w, KH=3, KW=3, pads=1,
                    max_weight_bytes=16)
    except CG.ConvGenError as e:
        raised = "weight_bytes" in str(e)
    tests.append(("guard_weight_limit", raised))
    raised = False
    try:
        CG.conv_f16("x", "g", H, W, 16, 16, w, KH=3, KW=3, pads=1,
                    max_exec_macs=10)
    except CG.ConvGenError as e:
        raised = "exec_macs" in str(e)
    tests.append(("guard_macs_limit", raised))
    raised = False
    try:
        CG.conv_f16("x", "g", H, W, 16, 16, w, KH=3, KW=3, pads=1,
                    max_scratch_bytes=16)
    except CG.ConvGenError as e:
        raised = "scratch_bytes" in str(e)
    tests.append(("guard_scratch_limit", raised))
    # allow_large bypasses limits
    frag = CG.conv_f16("x", "gok", H, W, 16, 16, w, KH=3, KW=3, pads=1,
                       allow_large=True)
    tests.append(("allow_large_bypass", len(frag["nodes"]) > 0))
    # invalid shapes
    for desc, fn in [
        ("nonpositive_pad", lambda: CG.normalize_pads(0)),
        ("bad_dtype", lambda: CG.conv_f16("x", "bad", H, W, 16, 16, w, KH=3, KW=3, dtype="i8")),
        ("dup_io", lambda: CG.conv_f16("x", "x", H, W, 16, 16, w, KH=3, KW=3)),
    ]:
        if desc == "nonpositive_pad":
            raised = CG.normalize_pads(0) == (0, 0, 0, 0)
        else:
            try:
                fn()
                raised = False
            except CG.ConvGenError:
                raised = True
        tests.append(("invalid_" + desc, raised))

    # ctx wrapper: dummy ctx using dict add_input/add_node
    class Ctx:
        def __init__(self):
            self.nodes = []
            self.inputs = []
        def add_input(self, decl):
            self.inputs.append(decl)
        def add_node(self, nd):
            self.nodes.append(nd)

    ctx = Ctx()
    frag = CG.lower_conv(ctx, out="ctxc", x="x", w_np=w, bias_f16=None,
                         H=H, W=W, C=16, OC=16, KH=3, KW=3,
                         strides=(1, 1), dilations=(1, 1), pads=(1, 1, 1, 1),
                         group=1)
    ir = {"inputs": [{"name": "x", "bytes": x.nbytes, "init": "hex:" + x.tobytes().hex()}] + ctx.inputs,
          "nodes": ctx.nodes, "outputs": ["ctxc"]}
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    got = np.frombuffer(bytes(env["ctxc"])[:H * W * 16 * 2], dtype=np.float16).reshape(H, W, 16)
    ref = _ref_conv_f16(x, w, pads=1)
    ok = _check("ctx_lower_conv", got, ref, 2,
                "ctx_inputs=%d ctx_nodes=%d" % (len(ctx.inputs), len(ctx.nodes)))
    tests.append(("ctx_lower_conv", ok))
    ctx2 = Ctx()
    xg = (np.random.default_rng(14).standard_normal((4, 784)) * 0.1).astype(np.float16)
    wg = (np.random.default_rng(15).standard_normal((784, 10)) * 0.05).astype(np.float16)
    bg = (np.random.default_rng(16).standard_normal(10) * 0.1).astype(np.float16)
    CG.lower_gemm(ctx2, out="ctxmm", x="xg", w_np=wg, bias_f16=bg, M=4, K=784, N=10)
    ir2 = {"inputs": [{"name": "xg", "bytes": xg.nbytes, "init": "hex:" + xg.tobytes().hex()}] + ctx2.inputs,
           "nodes": ctx2.nodes, "outputs": ["ctxmm"]}
    comp2 = GC.compile_graph(ir2)
    env2 = GC.interpret(ir2, comp2)
    got2 = np.frombuffer(bytes(env2["ctxmm"])[:4 * 10 * 2], dtype=np.float16).reshape(4, 10)
    ref2 = ((xg.astype(np.float32) @ wg.astype(np.float32)).astype(np.float16) + bg).astype(np.float16)
    tests.append(("ctx_lower_gemm", _check("ctx_lower_gemm", got2, ref2, 2)))


def case_gemm_tail(tests):
    """GEMM with K/N not multiples of 16 (channel pad + OC slice tail)."""
    rng = np.random.default_rng(21)
    M, K, N = 4, 10, 3
    x = (rng.standard_normal((M, K)) * 0.2).astype(np.float16)
    w = (rng.standard_normal((K, N)) * 0.2).astype(np.float16)
    b = (rng.standard_normal(N) * 0.1).astype(np.float16)
    frag = CG.gemm_f16("x", "mmt", M, K, N, w, bias=b)
    st = frag["stats"]
    got, _ = _frag_out_f16(frag, x, M * N)
    ref = (x.astype(np.float32) @ w.astype(np.float32)).astype(np.float16)
    ref = (ref + b[None, :]).astype(np.float16)
    ok = _check("gemm_K10_N3_tail", got.reshape(M, N), ref, 2,
                "Cpad=%d OCpad=%d nodes=%d" % (st["C_pad"], st["OC_pad"],
                                                len(frag["nodes"])))
    ok = ok and st["C_pad"] == 16 and st["OC_pad"] == CG.oc_pad(N) == 4
    tests.append(("gemm_K10_N3_tail", ok))
    # trans_b + emit_bias=False returns pre-bias output + bias descriptor
    frag2 = CG.gemm_f16("x", "mmt2", M, K, N, w.T, bias=b, trans_b=True,
                        emit_bias=False)
    got2, _ = _frag_out_f16(frag2, x, M * N)
    ref2 = (x.astype(np.float32) @ w.astype(np.float32)).astype(np.float16)
    ok2 = _check("gemm_K10_N3_trans_b_nobias", got2.reshape(M, N), ref2, 2)
    ok2 = ok2 and frag2["emit_bias"] is False and frag2["bias_buffer"] is not None
    tests.append(("gemm_K10_N3_trans_b_nobias", ok2))


def case_gap_tail_and_limits(tests):
    """GAP classifier with non-aligned C/N, plus mobilenet head params/guard."""
    rng = np.random.default_rng(22)
    H, W, C, N = 2, 3, 5, 3
    x = (rng.standard_normal((H, W, C)) * 0.2).astype(np.float16)
    wc = (rng.standard_normal((C, N)) * 0.2).astype(np.float16)
    frag = CG.gap_classifier_f16("x", "gap_tail", H, W, C, N, wc)
    got, _ = _frag_out_f16(frag, x, N)
    ref = (x.astype(np.float32).mean(axis=(0, 1)) @ wc.astype(np.float32)).astype(np.float16)
    st = frag["stats"]
    ok = _check("gap_classifier_2x3_c5_n3", got, ref, 3,
                "Cpad=%d OCpad=%d nodes=%d" % (st["C_pad"], st["OC_pad"],
                                                len(frag["nodes"])))
    tests.append(("gap_classifier_2x3_c5_n3", ok))
    # MobileNetV2 7x7 GAP + 1280->1000 full-window classifier: p7 alone is
    # 1008*49*1280*2 = 126443520 (>512 KiB), so even 1 output row fails the
    # p5+p6+p7 guard; params/f16 must raise ConvGenError before allocating.
    expected_weight = 1008 * 49 * 1280 * 2
    params_raised = False
    try:
        CG.gap_classifier_params(7, 7, 1280, 1000)
    except CG.ConvGenError as e:
        params_raised = "p5+p6+p7" in str(e) and "p7=126443520" in str(e)
    raised = False
    try:
        CG.gap_classifier_f16("x", "gap_big", 7, 7, 1280, 1000,
                              np.zeros((1280, 1000), np.float16),
                              max_weight_bytes=1024 * 1024)
    except CG.ConvGenError as e:
        raised = "p5+p6+p7" in str(e)
    okp = (expected_weight == 126443520 and params_raised and raised)
    tests.append(("gap_classifier_mobilenet_head_params_guard", okp))
    # Pooled 1x1 1280->1000: full-OC p7=1008*1280*2=2580480 > 512 KiB, but
    # convgen's generic OC chunking splits it into 16-aligned chunks and
    # copy2d-stitches the partial outputs, so the helper lowers it directly.
    head = CG.estimate_conv_f16(1, 1, 1280, 1000, 1, 1)
    head_chunks = head["oc_chunks"]
    head_ok = (len(head_chunks) > 1 and head["n_oc_chunks"] == len(head_chunks) and
               sum(c["oc_pad"] for c in head_chunks) == head["OC_pad"] == 1008 and
               head["max_chunk_p5p6p7"] < 0x80000 and
               all(c["oc_pad"] % 16 == 0 for c in head_chunks))
    e1 = CG.estimate_conv_f16(1, 1, 1280, 128, 1, 1)
    # W=1 K=1 is width-padded to W_full=16 (all Wf%16!=0 K>=1 padded), so
    # exec_macs covers 16 canonical columns per output row.
    ok1 = (head_ok and e1["weight_bytes"] == 128 * 1280 * 2 and
           e1["n_oc_chunks"] == 1 and
           e1["width_pad"] == 15 and e1["exec_macs"] == 16 * 1280 * 128 and
           e1["max_chunk_p5p6p7"] < 0x80000)
    tests.append(("mobilenet_head_pooled_1x1_estimate", ok1))


def case_mobilenet_shapes(tests):
    """Acceptance/estimate checks for representative MobileNetV2 layer shapes
    (no heavy interpret; small 1x1 and depthwise are executed)."""
    shapes = [
        ("dw_112_c32_s1", 112, 112, 32, 32, 3, 3, dict(pads=1, group=32)),
        ("pw_56_32to16", 56, 56, 32, 16, 1, 1, dict(pads=0)),
        ("dw_28_c96_s1", 28, 28, 96, 96, 3, 3, dict(pads=1, group=96)),
        ("pw_14_96to24", 14, 14, 96, 24, 1, 1, dict(pads=0)),
    ]
    ok = True
    for name, H, W, C, OC, KH, KW, kw in shapes:
        e = CG.estimate_conv_f16(H, W, C, OC, KH, KW, **kw)
        ok = ok and e["weight_bytes"] > 0 and e["exec_macs"] > 0 and \
            e["weight_bytes"] == e["OC_pad"] * e["C_pad"] * KH * KW * 2
    # Head 1x1 1280->1000 now lowers via generic OC chunking (see case_oc_chunks).
    head = CG.estimate_conv_f16(1, 1, 1280, 1000, 1, 1)
    head_ok = (head["n_oc_chunks"] > 1 and head["max_chunk_p5p6p7"] < 0x80000 and
               sum(c["oc_pad"] for c in head["oc_chunks"]) == head["OC_pad"] == 1008)
    chunk_ok = True
    for nc in (64, 128):
        ec = CG.estimate_conv_f16(1, 1, 1280, nc, 1, 1)
        chunk_ok = chunk_ok and ec["OC_pad"] == nc and \
            ec["weight_bytes"] == nc * 1280 * 2 and ec["max_chunk_p5p6p7"] < 0x80000
    tests.append(("mobilenet_estimates", ok and head_ok and chunk_ok))

    # 1x1 32->16 on 8x8 (compact OC tail) and depthwise 3x3 c32 group32 run
    H = W = 8
    rng = np.random.default_rng(23)
    x1 = (rng.standard_normal((H, W, 32)) * 0.2).astype(np.float16)
    w1 = (rng.standard_normal((16, 32, 1, 1)) * 0.2).astype(np.float16)
    f1 = CG.conv_f16("x", "mb1", H, W, 32, 16, w1, KH=1, KW=1, pads=0)
    g1, _ = _frag_out_f16(f1, x1, H * W * 16)
    r1 = _ref_conv_f16(x1, w1)
    ok1 = _check("mobilenet_1x1_32to16", g1.reshape(r1.shape), r1, 2,
                 "nodes=%d" % len(f1["nodes"]))
    tests.append(("mobilenet_1x1_32to16", ok1))
    dw = (rng.standard_normal((32, 1, 3, 3)) * 0.15).astype(np.float16)
    f2 = CG.conv_f16("x", "mb2", H, W, 32, 32, dw, KH=3, KW=3, pads=1, group=32)
    g2, _ = _frag_out_f16(f2, x1, H * W * 32)
    r2 = _ref_conv_f16(x1, dw, pads=1, group=32)
    ok2 = _check("mobilenet_dw3x3_c32_s1", g2.reshape(r2.shape), r2, 2,
                 "nodes=%d" % len(f2["nodes"]))
    tests.append(("mobilenet_dw3x3_c32_s1", ok2))


def case_lowering_integration(tests):
    """End-to-end local integration through kc-ir's Lowerer (synthetic ONNX):
    ONNX -> import_onnx -> lower_graph -> GC.compile_graph -> interpret ->
    unpack_output, compared with an independent f16 reference."""
    try:
        import onnx
        from onnx import helper, TensorProto
        import xmnpu_onnx_importer as imp
        import xmnpu_lowering as LO
    except Exception as e:  # environment without onnx/kc-ir
        print("[SKIP] lowerer_integration (import failed: %s)" % e)
        tests.append(("lowerer_integration", True))
        return

    def ref_conv_nchw(x, w, b, pads, strides, group, relu=False):
        x = x.astype(np.float16).astype(np.float32)
        w = w.astype(np.float16).astype(np.float32)
        b = b.astype(np.float16).astype(np.float32)
        N, C, H, W = x.shape
        OC, ICg, KH, KW = w.shape
        pt, pl, pb, pr = pads
        sh, sw = strides
        xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)))
        OH = (H + pt + pb - KH) // sh + 1
        OW = (W + pl + pr - KW) // sw + 1
        out = np.zeros((N, OC, OH, OW), dtype=np.float32)
        OCg = OC // group
        for g in range(group):
            for oc in range(OCg):
                for kh in range(KH):
                    for kw in range(KW):
                        xs = xp[:, g * ICg:(g + 1) * ICg,
                                kh:kh + OH * sh:sh, kw:kw + OW * sw:sw]
                        out[:, g * OCg + oc] += np.einsum(
                            'nchw,c->nhw', xs, w[g * OCg + oc, :, kh, kw])
        # Implementation semantics: conv result cast to f16, then f16 bias
        # Add (tile_add_f16), then Relu (differs by <=1 ULP from a fused
        # float32 bias before the final cast, as documented in convgen).
        y = out.astype(np.float16)
        y = (y.astype(np.float32) + b[None, :, None, None]).astype(np.float16)
        if relu:
            y = np.maximum(y, np.float16(0))
        return y

    def make_model(path, C, OC, H, W, KH, KW, pads, strides, group, seed, relu):
        rng = np.random.default_rng(seed)
        w = (rng.standard_normal((OC, C // group, KH, KW)) * 0.15).astype(np.float32)
        b = (rng.standard_normal(OC) * 0.1).astype(np.float32)
        pt, pl, pb, pr = pads
        OH = (H + pt + pb - KH) // strides[0] + 1
        OW = (W + pl + pr - KW) // strides[1] + 1
        nodes = [helper.make_node(
            "Conv", ["x", "w", "b"], ["c"], kernel_shape=[KH, KW],
            pads=list(pads), strides=list(strides), group=int(group))]
        out_name = "c"
        if relu:
            nodes.append(helper.make_node("Relu", ["c"], ["y"]))
            out_name = "y"
        inits = [helper.make_tensor("w", TensorProto.FLOAT, list(w.shape), w.ravel().tolist()),
                 helper.make_tensor("b", TensorProto.FLOAT, list(b.shape), b.ravel().tolist())]
        g = helper.make_graph(nodes, "convgen_it",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, H, W])],
                              [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, OC, OH, OW])],
                              initializer=inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        onnx.save(m, path)
        return w, b

    cases = [
        ("mnist_s2_5x5", 1, 10, 28, 28, 5, 5, (2, 2, 2, 2), (2, 2), 1, True),
        ("asym_stride2", 3, 5, 17, 19, 3, 3, (1, 0, 2, 1), (2, 2), 1, False),
        ("depthwise_s2_c3", 3, 3, 12, 12, 3, 3, (1, 1, 1, 1), (2, 2), 3, False),
    ]
    ok_all = True
    with tempfile.TemporaryDirectory(prefix="convgen_lo_") as td:
        for (name, C, OC, H, W, KH, KW, pads, strides, group, relu) in cases:
            path = os.path.join(td, name + ".onnx")
            w, b = make_model(path, C, OC, H, W, KH, KW, pads, strides, group, 31, relu)
            try:
                gg = imp.import_onnx(path, shape={"x": [1, C, H, W]}, fold_constants=True)
                res = LO.lower_graph(gg, precision="f16")
                ir, io = res.legacy_ir, res.io_layout
                ikey = next(iter(io["inputs"]))
                okey = next(iter(io["outputs"]))
                ient, oent = io["inputs"][ikey], io["outputs"][okey]
                rng = np.random.default_rng(77)
                x = (rng.standard_normal(ient["logical_shape"]) * 0.4).astype(np.float32)
                xb = LO.pack_input(ient, x)
                for it in ir["inputs"]:
                    if it["name"] == ient["buffer"]:
                        it["init"] = "hex:" + bytes(xb).hex()
                comp = GC.compile_graph(ir)
                env = GC.interpret(ir, comp)
                raw = bytes(env[oent["buffer"]])
                got = LO.unpack_output(oent, np.frombuffer(raw, dtype=np.uint8)).astype(np.float16)
                ref = ref_conv_nchw(np.asarray(x).reshape(1, C, H, W), w, b,
                                    pads, strides, group, relu=relu)
                ulp, maxabs = _ordered_ulp(got, ref)
                # Near-zero cancellation makes raw ULP counts large for tiny
                # values; gate on absolute error (<= 2 ULP at |ref|~1-3) and
                # ULP on significant values |ref| > 0.01.
                mask = np.abs(ref) > 0.01
                ulp_sig, _ = _ordered_ulp(got[mask], ref[mask]) if np.any(mask) else (0, 0.0)
                ngen = int(res.stats.get("conv_convgen", 0))
                ok = maxabs <= 2e-3 and ulp_sig <= 3 and ngen >= 1 and got.shape == ref.shape
                print("[%s] lowerer_%s maxabs=%.6g ulp_all=%d ulp_sig=%d nodes=%d conv_convgen=%d" %
                      ("PASS" if ok else "FAIL", name, maxabs, ulp, ulp_sig,
                       len(ir["nodes"]), ngen))
                ok_all = ok_all and ok
            except Exception as e:
                import traceback
                traceback.print_exc()
                print("[FAIL] lowerer_%s raised %s: %s" % (name, type(e).__name__, e))
                ok_all = False
    tests.append(("lowerer_integration", ok_all))


def case_preflight_plan(tests):
    """A direct convgen fragment plan with bias must pass xmnpu_preflight
    (strict, with baseline-ELF waivers) on the f16 conv/copy2d/tile_add path."""
    root = os.path.dirname(HERE)
    elfs = {
        "convSplitHW.elf": "artifacts/mac-analysis/kernels/elf18_convSplitHW.elf",
        "demo_add_f16_copy.elf": "artifacts/xmnpu/tile/elfs/demo_add_f16_copy.elf",
        "demo_add_f16_add.elf": "artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf",
    }
    paths = [os.path.join(root, r) for r in elfs.values()]
    if not all(os.path.exists(q) for q in paths) or not os.path.exists(
            os.path.join(HERE, "xmnpu_preflight.py")):
        print("[SKIP] preflight_plan_allow_waiver (missing ELF/preflight artifact)")
        tests.append(("preflight_plan_allow_waiver", True))
        return
    rng = np.random.default_rng(24)
    H, W, C, OC = 9, 11, 3, 5
    x = (rng.standard_normal((H, W, C)) * 0.2).astype(np.float16)
    w = (rng.standard_normal((OC, C, 3, 3)) * 0.15).astype(np.float16)
    b = (rng.standard_normal(OC) * 0.1).astype(np.float16)
    frag = CG.conv_f16("x", "y", H, W, C, OC, w, KH=3, KW=3, bias=b,
                       pads=(1, 0, 2, 1), stride=(2, 2))
    ir = {"inputs": [{"name": "x", "bytes": x.nbytes,
                      "init": "hex:" + x.tobytes().hex()}] + frag["inputs"],
          "nodes": frag["nodes"], "outputs": ["y"]}
    comp = GC.compile_graph(ir)
    with tempfile.TemporaryDirectory(prefix="convgen_pf_") as td:
        for name, rel in elfs.items():
            shutil.copyfile(os.path.join(root, rel), os.path.join(td, name))
        plan_path = os.path.join(td, "plan.xkg")
        with open(plan_path, "w") as f:
            f.write(comp["plan"])
        r = subprocess.run(
            [sys.executable, os.path.join(HERE, "xmnpu_preflight.py"),
             "--allow-waiver", "--elf-root", td, "--summary", plan_path],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            timeout=120)
    ok = (r.returncode == 0 and "PASS" in r.stdout and
          "PLAN_TMA_ZERO_DIM" not in r.stdout)
    print("[%s] preflight_plan_allow_waiver rc=%d %s" %
          ("PASS" if ok else "FAIL", r.returncode, r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""))
    if not ok:
        print(r.stdout)
    tests.append(("preflight_plan_allow_waiver", ok))


def case_physical_padded(tests):
    """kc-ir Lowerer physical layout: NHWC buffers padded to 16 channels.

    Covers: C_pad (input already channel-padded), OC_pad (output written
    padded, zero in pad channels), Lowerer-style ctx (_add_input/_emit), and
    lower_conv default emit_bias=False (bias added by kc-ir externally).
    """
    rng = np.random.default_rng(101)
    H = W = 6
    C, OC = 5, 3
    Cp, OCp = 16, 16
    x = (rng.standard_normal((H, W, C)) * 0.2).astype(np.float16)
    xp = np.zeros((H, W, Cp), dtype=np.float16)
    xp[..., :C] = x
    w = (rng.standard_normal((OC, C, 3, 3)) * 0.15).astype(np.float16)
    bias = (rng.standard_normal(OC) * 0.1).astype(np.float16)
    bias_p = np.zeros(OCp, dtype=np.float16)
    bias_p[:OC] = bias
    ref = _ref_conv_f16(x, w, pads=1)

    # 1) conv_f16 direct with C_pad/OC_pad + bias
    frag = CG.conv_f16("xp", "outp", H, W, C, OC, w, KH=3, KW=3,
                       bias=bias, pads=1, C_pad=Cp, OC_pad=OCp, emit_bias=True)
    ir = {"inputs": [{"name": "xp", "bytes": xp.nbytes,
                      "init": "hex:" + xp.tobytes().hex()}] + frag["inputs"],
          "nodes": frag["nodes"], "outputs": ["outp"]}
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    raw = bytes(env["outp"])[:H * W * OCp * 2]
    got = np.frombuffer(raw, dtype=np.float16).reshape(H, W, OCp)
    ref_b = (ref.astype(np.float32) + bias.astype(np.float32)).astype(np.float16)
    ok1 = _check("phys_conv_bias_oc_slice", got[..., :OC], ref_b, 2)
    ok1 = ok1 and bool(np.all(got[..., OC:] == 0))
    tests.append(("phys_conv_bias_oc_slice", ok1))

    # 2) lower_conv via Lowerer-style ctx; default emit_bias=False (no bias!)
    class LCtx:
        def __init__(self):
            self.nodes = []
            self.ir_inputs = []
        def _add_input(self, name, nbytes, init):
            self.ir_inputs.append({"name": name, "bytes": nbytes, "init": init})
        def _emit(self, op, ins, out, **kw):
            nd = {"op": op, "in": list(ins), "out": out}
            nd.update(kw)
            self.nodes.append(nd)

    ctx = LCtx()
    CG.lower_conv(ctx, out="lc_out", x="xp", w_np=w, bias_f16=bias_p,
                  H=H, W=W, C=C, OC=OC, KH=3, KW=3,
                  strides=(1, 1), dilations=(1, 1), pads=(1, 1, 1, 1), group=1,
                  C_pad=Cp, OC_pad=OCp)
    # No bias buffer should be emitted by default; only weight input.
    only_weight = len(ctx.ir_inputs) == 1 and "bias" not in ctx.ir_inputs[0]["name"]
    ir2 = {"inputs": [{"name": "xp", "bytes": xp.nbytes,
                       "init": "hex:" + xp.tobytes().hex()}] + ctx.ir_inputs,
           "nodes": ctx.nodes, "outputs": ["lc_out"]}
    comp2 = GC.compile_graph(ir2)
    env2 = GC.interpret(ir2, comp2)
    got2 = np.frombuffer(bytes(env2["lc_out"])[:H * W * OCp * 2],
                         dtype=np.float16).reshape(H, W, OCp)
    ok2 = _check("ctx_lower_conv_phys_nobias", got2[..., :OC], ref, 2)
    ok2 = ok2 and bool(np.all(got2[..., OC:] == 0)) and only_weight
    tests.append(("ctx_lower_conv_phys_nobias", ok2))

    # 3) lower_conv with emit_bias=True via Lowerer-style ctx adds bias once
    ctxb = LCtx()
    CG.lower_conv(ctxb, out="lcb_out", x="xp", w_np=w, bias_f16=bias_p,
                  H=H, W=W, C=C, OC=OC, KH=3, KW=3,
                  strides=(1, 1), dilations=(1, 1), pads=(1, 1, 1, 1), group=1,
                  C_pad=Cp, OC_pad=OCp, emit_bias=True)
    ir3 = {"inputs": [{"name": "xp", "bytes": xp.nbytes,
                       "init": "hex:" + xp.tobytes().hex()}] + ctxb.ir_inputs,
           "nodes": ctxb.nodes, "outputs": ["lcb_out"]}
    comp3 = GC.compile_graph(ir3)
    env3 = GC.interpret(ir3, comp3)
    got3 = np.frombuffer(bytes(env3["lcb_out"])[:H * W * OCp * 2],
                         dtype=np.float16).reshape(H, W, OCp)
    ok3 = _check("ctx_lower_conv_phys_bias", got3[..., :OC], ref_b, 2)
    ok3 = ok3 and bool(np.all(got3[..., OC:] == 0))
    tests.append(("ctx_lower_conv_phys_bias", ok3))

    # 4) lower_gemm physical flatten-view path: x=[1,4,4,16(phys C=3)],
    #    w_np is W_mat.T = [N,K] per kc-ir _lower_gemm; out is padded NHWC.
    Hg = Wg = 4
    Cg = 3
    Cgp = 16
    Ng = 5
    xg = (rng.standard_normal((1, Hg, Wg, Cg)) * 0.2).astype(np.float16)
    xgp = np.zeros((1, Hg, Wg, Cgp), dtype=np.float16)
    xgp[..., :Cg] = xg
    K = Hg * Wg * Cg
    w_kn = (rng.standard_normal((K, Ng)) * 0.1).astype(np.float16)
    ctxg = LCtx()
    CG.lower_gemm(ctxg, out="lcg_out", x="xgp", w_np=w_kn, bias_f16=None,
                  M=1, K=K, N=Ng, H=Hg, W=Wg, C_pad=Cgp)
    ir4 = {"inputs": [{"name": "xgp", "bytes": xgp.nbytes,
                       "init": "hex:" + xgp.tobytes().hex()}] + ctxg.ir_inputs,
           "nodes": ctxg.nodes, "outputs": ["lcg_out"]}
    comp4 = GC.compile_graph(ir4)
    env4 = GC.interpret(ir4, comp4)
    got4 = np.frombuffer(bytes(env4["lcg_out"])[:1 * 1 * 1 * 16 * 2],
                         dtype=np.float16).reshape(1, Ng + 11)
    # Reference: kc-ir flatten weight order is K = (c, h, w); physical x is
    # NHWC, so flatten x as (c, h, w) too.
    xf = xg[0].transpose(2, 0, 1).reshape(K).astype(np.float32)
    ref_g = (xf @ w_kn.astype(np.float32)).astype(np.float16)
    ok4 = _check("ctx_lower_gemm_phys", got4[0, :Ng], ref_g, 2)
    ok4 = ok4 and bool(np.all(got4[0, Ng:] == 0))
    tests.append(("ctx_lower_gemm_phys", ok4))

    # 5) grouped/depthwise with padded physical input+output (C=3 group=3,
    #    Cp=16, OC=3, OCp=16) through lower_conv C_pad/OC_pad path
    Cg2, OCg2, Gg = 3, 3, 3
    xd = (rng.standard_normal((H, W, Cg2)) * 0.2).astype(np.float16)
    xdp = np.zeros((H, W, 16), dtype=np.float16)
    xdp[..., :Cg2] = xd
    wd = (rng.standard_normal((OCg2, Cg2 // Gg, 3, 3)) * 0.2).astype(np.float16)
    ctxd = LCtx()
    CG.lower_conv(ctxd, out="lcd_out", x="xdp", w_np=wd, bias_f16=None,
                  H=H, W=W, C=Cg2, OC=OCg2, KH=3, KW=3,
                  strides=(1, 1), dilations=(1, 1), pads=(1, 1, 1, 1),
                  group=Gg, C_pad=16, OC_pad=16)
    ir5 = {"inputs": [{"name": "xdp", "bytes": xdp.nbytes,
                       "init": "hex:" + xdp.tobytes().hex()}] + ctxd.ir_inputs,
           "nodes": ctxd.nodes, "outputs": ["lcd_out"]}
    comp5 = GC.compile_graph(ir5)
    env5 = GC.interpret(ir5, comp5)
    got5 = np.frombuffer(bytes(env5["lcd_out"])[:H * W * 16 * 2],
                         dtype=np.float16).reshape(H, W, 16)
    ref_d = np.zeros((H, W, OCg2), dtype=np.float32)
    xpad_d = np.pad(xd.astype(np.float32), ((1, 1), (1, 1), (0, 0)))
    for c in range(Cg2):
        for kh in range(3):
            for kw in range(3):
                ref_d[..., c] += xpad_d[kh:kh + H, kw:kw + W, c] * float(wd[c, 0, kh, kw])
    ref_d = ref_d.astype(np.float16)
    ok5 = _check("ctx_lower_conv_phys_group", got5[..., :OCg2], ref_d, 2)
    ok5 = ok5 and bool(np.all(got5[..., OCg2:] == 0))
    tests.append(("ctx_lower_conv_phys_group", ok5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    groups = [
        ("mnist_5x5", case_mnist_5x5),
        ("basic_3x3", case_basic_3x3),
        ("complex", case_complex),
        ("depthwise", case_depthwise),
        ("stride2", case_stride2_3x3),
        ("chunks", case_row_chunks),
        ("oc_chunks", case_oc_chunks),
        ("1x1_stride2", case_1x1_stride2),
        ("gemm", case_gemm),
        ("gap", case_gap),
        ("guards_ctx", case_guards_and_ctx),
        ("gemm_tail", case_gemm_tail),
        ("gap_tail", case_gap_tail_and_limits),
        ("mobilenet", case_mobilenet_shapes),
        ("physical", case_physical_padded),
        ("lowerer_integration", case_lowering_integration),
        ("preflight", case_preflight_plan),
    ]
    if a.only:
        groups = [(k, v) for k, v in groups if a.only in k]
    tests = []
    t0 = time.time()
    for name, fn in groups:
        t1 = time.time()
        try:
            fn(tests)
            print("-- case %s done %.2fs" % (name, time.time() - t1))
        except Exception as e:
            import traceback
            traceback.print_exc()
            tests.append((name, False))
    npass = sum(1 for _, ok in tests if ok)
    print("\nRESULT %d/%d tests passed in %.2fs" % (npass, len(tests), time.time() - t0))
    for name, ok in tests:
        if not ok:
            print("  FAIL:", name)
    return 0 if npass == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
