#!/usr/bin/env python3
"""P1 Stage B: ONNX Conv2D (rank-4 NCHW) batch N>1 host-lowering regression.

Scope (Stage B): Conv rank-4 NCHW [N,C,H,W], f16, **N>1** (N=2/3), static
shape, const weights/bias, auto_pad=NOTSET.  Geometries covered: basic
k=3/pad=1, stride=2, dilation=2, asymmetric pads, group/depthwise, no-bias.
Lowering decomposes per batch (copy2d extract -> single-image conv -> copy2d
assemble -> single bias broadcast); it reuses the existing stock/convgen
single-image geometry, so no new ELF/kernel/runtime and no N=1 behavior change.

Numeric reference is an independent numpy fp32 Conv2D; comparison is run
through the lowered legacy xkg IR interpreted by xmnpu_graph_compiler (f16
path).  Tolerance accounts for f16 rounding (atol 2e-2, rtol 2e-2), matching
the Stage A Conv1d suite; channel counts are kept modest so f16 accumulation
error stays well inside that bound (actual max errors are printed).

Stage C extends batch support to rank-3 Conv1d N>1 (per-batch decomposition on
the lifted H=1, W=L geometry).  ConvTranspose rank-4 N>1 is lowered per-batch
(zero-insertion upsampling and the equivalent Conv both run per batch); rank-3
ConvTranspose1d N>1 is now lowered per-batch too (Stage B; see
test_xmnpu_onnx_convtranspose1d_batch.py).  N=1 Conv2D is sanity-checked here to
guard against regression.

No device, no NPU, no guard/preflight/ELF/kernel-lib changes.
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PASS = 0
FAIL = 0
ATOL = 2e-2
RTOL = 2e-2


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        print("FAIL  %s  %s" % (name, detail))
    return bool(cond)


def _save_model(path, nodes, inputs, outputs, inits, opset=13):
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(arr), name=nm) for nm, arr in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def _ref_conv2d(x, w, b, *, strides=(1, 1), dilations=(1, 1), pads=(0, 0, 0, 0), group=1):
    # x [N,C,H,W], w [OC,C/G,KH,KW], b [OC] or None -> [N,OC,OH,OW] fp32.
    # Independent per-sample reference (loops over batch/group/channel/kernel).
    N, C, H, W = x.shape
    OC, Cg, KH, KW = w.shape
    pt, pl, pb, pr = [int(p) for p in pads]
    SH, SW = [int(s) for s in strides]
    DH, DW = [int(d) for d in dilations]
    xpad = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (pt, pb), (pl, pr)))
    OH = (H + pt + pb - DH * (KH - 1) - 1) // SH + 1
    OW = (W + pl + pr - DW * (KW - 1) - 1) // SW + 1
    y = np.zeros((N, OC, OH, OW), dtype=np.float32)
    ocg = OC // group
    for n in range(N):
        for g in range(group):
            for oc in range(g * ocg, (g + 1) * ocg):
                wc0 = g * Cg
                acc = np.zeros((OH, OW), dtype=np.float32)
                for ic in range(Cg):
                    for kh in range(KH):
                        for kw in range(KW):
                            hp = kh * DH
                            wp = kw * DW
                            acc += xpad[n, wc0 + ic, hp:hp + OH * SH:SH,
                                     wp:wp + OW * SW:SW] * w[oc, ic, kh, kw]
                y[n, oc] = acc
    if b is not None:
        y += np.asarray(b, dtype=np.float32).reshape(1, -1, 1, 1)
    return y.astype(np.float32)


def _ref_convtranspose2d(x, w, b, *, strides=(1, 1), dilations=(1, 1), pads=(0, 0, 0, 0),
                         group=1, output_padding=(0, 0)):
    # x [N,C,H,W], w [C,OC/G,KH,KW], b [OC] or None -> [N,OC,OH,OW] fp32.
    # Independent per-sample scatter-add ConvTranspose reference (fp64 accumulate).
    N, C, H, W = x.shape
    Cw, OCg, KH, KW = w.shape
    pt, pl, pb, pr = [int(p) for p in pads]
    SH, SW = [int(s) for s in strides]
    DH, DW = [int(d) for d in dilations]
    oph, opw = [int(o) for o in output_padding]
    OH = SH * (H - 1) + oph + DH * (KH - 1) + 1 - pt - pb
    OW = SW * (W - 1) + opw + DW * (KW - 1) + 1 - pl - pr
    oc = OCg * group
    icg = C // group
    xf = x.astype(np.float64)
    wf = w.astype(np.float64)
    y = np.zeros((N, oc, OH, OW), dtype=np.float64)
    for n in range(N):
        for g in range(group):
            c0 = g * icg
            o0 = g * OCg
            for ic in range(icg):
                for iy in range(H):
                    for ix in range(W):
                        xv = xf[n, c0 + ic, iy, ix]
                        for ky in range(KH):
                            oy = iy * SH - pt + ky * DH
                            if oy < 0 or oy >= OH:
                                continue
                            for kx in range(KW):
                                ox = ix * SW - pl + kx * DW
                                if ox < 0 or ox >= OW:
                                    continue
                                y[n, o0:o0 + OCg, oy, ox] += xv * wf[c0 + ic, :, ky, kx]
    if b is not None:
        y += np.asarray(b, dtype=np.float64).reshape(1, oc, 1, 1)
    return y.astype(np.float32)


def _run_conv2d(model_path, x):
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["x"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    in_buf = inp["buffer"]
    out_buf = out_ent["buffer"]
    # Stage B contract: rank-4 NCHW logical <-> NHWC [N,H,W,Cp] physical.
    assert inp["logical_layout"] == "NCHW", inp["logical_layout"]
    assert inp["physical_layout"] == "NHWC", inp["physical_layout"]
    assert out_ent["logical_layout"] == "NCHW", out_ent["logical_layout"]
    assert out_ent["physical_layout"] == "NHWC", out_ent["physical_layout"]
    N, C, H, W = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((N, H, W, Cp), dtype=np.float16)
    phys[:, :, :, :C] = np.asarray(x, dtype=np.float16).transpose(0, 2, 3, 1)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == in_buf:
            it["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_buf]
    out_arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    No, Co, OH, OW = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = out_arr[:No * OH * OW * CpO].reshape(No, OH, OW, CpO)
    out_nchw = out_phys[:, :, :, :Co].transpose(0, 3, 1, 2)
    return out_nchw, res, inp, out_ent


def _ref_conv1d(x, w, b, *, stride=1, dilation=1, pads=(0, 0), group=1):
    # x [N,C,L], w [OC,C/G,K], b [OC] or None -> [N,OC,OL] fp32.
    N, C, Lx = x.shape
    OC, Cg, K = w.shape
    pl, pr = [int(p) for p in pads]
    xpad = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (pl, pr)))
    OL = (Lx + pl + pr - dilation * (K - 1) - 1) // stride + 1
    y = np.zeros((N, OC, OL), dtype=np.float32)
    ocg = OC // group
    for n in range(N):
        for g in range(group):
            for oc in range(g * ocg, (g + 1) * ocg):
                for ic in range(g * Cg, (g + 1) * Cg):
                    wc = ic - g * Cg
                    for k in range(K):
                        pos = k * dilation
                        y[n, oc] += xpad[n, ic, pos:pos + OL * stride:stride] * w[oc, wc, k]
    if b is not None:
        y += np.asarray(b, dtype=np.float32).reshape(1, -1, 1)
    return y.astype(np.float32)


def _run_conv1d(model_path, x):
    # Stage C contract: rank-3 NCL logical <-> NHWC [N,1,L,Cp] physical.
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["x"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    in_buf = inp["buffer"]
    out_buf = out_ent["buffer"]
    assert inp["logical_layout"] == "NCL", inp["logical_layout"]
    assert inp["physical_layout"] == "NHWC", inp["physical_layout"]
    assert out_ent["logical_layout"] == "NCL", out_ent["logical_layout"]
    assert out_ent["physical_layout"] == "NHWC", out_ent["physical_layout"]
    N, C, Lx = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((N, 1, Lx, Cp), dtype=np.float16)
    phys[:, 0, :, :C] = np.asarray(x, dtype=np.float16).transpose(0, 2, 1)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == in_buf:
            it["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_buf]
    out_arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    No, Co, Lo = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = out_arr[:No * 1 * Lo * CpO].reshape(No, 1, Lo, CpO)
    out_ncl = out_phys[:, 0, :, :Co].transpose(0, 2, 1).reshape(No, Co, Lo)
    return out_ncl, res, inp, out_ent


def _make_conv2d_model(tmp, *, x_shape, w, b=None, strides=(1, 1), dilations=(1, 1),
                       pads=(0, 0, 0, 0), group=1, kernel_shape=None, auto_pad="NOTSET"):
    N, C, H, W = x_shape
    OC, Cg, KH, KW = w.shape
    KHk = int(kernel_shape[0]) if kernel_shape else KH
    KWk = int(kernel_shape[1]) if kernel_shape else KW
    attrs = dict(dilations=[int(d) for d in dilations], group=int(group),
                 kernel_shape=[KHk, KWk], strides=[int(s) for s in strides])
    if auto_pad != "NOTSET":
        attrs["auto_pad"] = auto_pad
    else:
        attrs["pads"] = [int(p) for p in pads]
    ins = ["x", "w"] + (["b"] if b is not None else [])
    node = helper.make_node("Conv", ins, ["y"], **attrs)
    inits = {"w": np.asarray(w, np.float32)}
    if b is not None:
        inits["b"] = np.asarray(b, np.float32)
    pt, pl, pb, pr = [int(p) for p in pads]
    SH, SW = [int(s) for s in strides]
    DH, DW = [int(d) for d in dilations]
    OH = (H + pt + pb - DH * (KHk - 1) - 1) // SH + 1
    OW = (W + pl + pr - DW * (KWk - 1) - 1) // SW + 1
    return _save_model(
        os.path.join(tmp, "m.onnx"), [node],
        [("x", TensorProto.FLOAT, [N, C, H, W])],
        [("y", TensorProto.FLOAT, [N, OC, OH, OW])],
        inits,
    )


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_conv_batch_")
    rng = np.random.default_rng(0)

    # 1) N=2 basic k=3 pad=1 stride=1 (+bias)
    x = rng.standard_normal((2, 3, 6, 6), dtype=np.float32)
    w = rng.standard_normal((4, 3, 3, 3), dtype=np.float32)
    b = rng.standard_normal((4,), dtype=np.float32)
    p = _make_conv2d_model(tmp, x_shape=x.shape, w=w, b=b, pads=(1, 1, 1, 1))
    got, res, inp, out_ent = _run_conv2d(p, x)
    ref = _ref_conv2d(x, w, b, pads=(1, 1, 1, 1))
    err = float(np.max(np.abs(got - ref)))
    check("conv2d N=2 basic shape/layout",
          list(got.shape) == [2, 4, 6, 6] and inp["logical_layout"] == "NCHW"
          and out_ent["physical_layout"] == "NHWC",
          "got=%s inp=%s out=%s" % (got.shape, inp, out_ent))
    check("conv2d N=2 basic numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 2) N=3 basic (no bias) — confirms batch dim scales, not just N=2
    x = rng.standard_normal((3, 2, 5, 5), dtype=np.float32)
    w = rng.standard_normal((3, 2, 3, 3), dtype=np.float32)
    p = _make_conv2d_model(tmp, x_shape=x.shape, w=w, b=None, pads=(1, 1, 1, 1))
    got, _, _, _ = _run_conv2d(p, x)
    ref = _ref_conv2d(x, w, None, pads=(1, 1, 1, 1))
    err = float(np.max(np.abs(got - ref)))
    check("conv2d N=3 basic shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("conv2d N=3 basic numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 3) N=2 stride=2 no pad
    x = rng.standard_normal((2, 2, 8, 8), dtype=np.float32)
    w = rng.standard_normal((3, 2, 3, 3), dtype=np.float32)
    b = np.zeros((3,), dtype=np.float32)
    p = _make_conv2d_model(tmp, x_shape=x.shape, w=w, b=b, strides=(2, 2), pads=(0, 0, 0, 0))
    got, _, _, _ = _run_conv2d(p, x)
    ref = _ref_conv2d(x, w, b, strides=(2, 2), pads=(0, 0, 0, 0))
    err = float(np.max(np.abs(got - ref)))
    check("conv2d N=2 stride2 shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("conv2d N=2 stride2 numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 4) N=2 dilation=2
    x = rng.standard_normal((2, 2, 9, 9), dtype=np.float32)
    w = rng.standard_normal((3, 2, 3, 3), dtype=np.float32)
    p = _make_conv2d_model(tmp, x_shape=x.shape, w=w, b=None, dilations=(2, 2), pads=(2, 2, 2, 2))
    got, _, _, _ = _run_conv2d(p, x)
    ref = _ref_conv2d(x, w, None, dilations=(2, 2), pads=(2, 2, 2, 2))
    err = float(np.max(np.abs(got - ref)))
    check("conv2d N=2 dilation2 shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("conv2d N=2 dilation2 numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 5) N=2 asymmetric pads (pt!=pb, pl!=pr)
    x = rng.standard_normal((2, 2, 6, 6), dtype=np.float32)
    w = rng.standard_normal((2, 2, 3, 3), dtype=np.float32)
    b = rng.standard_normal((2,), dtype=np.float32)
    p = _make_conv2d_model(tmp, x_shape=x.shape, w=w, b=b, pads=(0, 2, 1, 0))
    got, _, _, _ = _run_conv2d(p, x)
    ref = _ref_conv2d(x, w, b, pads=(0, 2, 1, 0))
    err = float(np.max(np.abs(got - ref)))
    check("conv2d N=2 asym-pad shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("conv2d N=2 asym-pad numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 6) N=2 group/depthwise (group=C=OC)
    x = rng.standard_normal((2, 4, 7, 7), dtype=np.float32)
    w = rng.standard_normal((4, 1, 3, 3), dtype=np.float32)
    b = rng.standard_normal((4,), dtype=np.float32)
    p = _make_conv2d_model(tmp, x_shape=x.shape, w=w, b=b, pads=(1, 1, 1, 1), group=4)
    got, _, _, _ = _run_conv2d(p, x)
    ref = _ref_conv2d(x, w, b, pads=(1, 1, 1, 1), group=4)
    err = float(np.max(np.abs(got - ref)))
    check("conv2d N=2 depthwise/group shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("conv2d N=2 depthwise/group numeric (max_abs=%.4g)" % err, err <= 3e-2, "max_abs=%g" % err)

    # 7) N=1 sanity — Stage A behavior must not regress
    x = rng.standard_normal((1, 3, 6, 6), dtype=np.float32)
    w = rng.standard_normal((4, 3, 3, 3), dtype=np.float32)
    b = rng.standard_normal((4,), dtype=np.float32)
    p = _make_conv2d_model(tmp, x_shape=x.shape, w=w, b=b, pads=(1, 1, 1, 1))
    got, _, _, _ = _run_conv2d(p, x)
    ref = _ref_conv2d(x, w, b, pads=(1, 1, 1, 1))
    err = float(np.max(np.abs(got - ref)))
    check("conv2d N=1 sanity numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 8) rank-3 Conv1d N>1 (Stage C): per-batch decomposition, NCL layout preserved
    x3 = rng.standard_normal((2, 2, 5), dtype=np.float32)
    w3 = rng.standard_normal((3, 2, 3), dtype=np.float32)
    b3 = rng.standard_normal((3,), dtype=np.float32)
    node = helper.make_node("Conv", ["x", "w", "b"], ["y"], strides=[1], dilations=[1],
                            pads=[1, 1], group=1, kernel_shape=[3])
    graph = helper.make_graph([node], "g",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2, 5])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3, 5])],
                              [numpy_helper.from_array(w3, "w"), numpy_helper.from_array(b3, "b")])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    onnx.checker.check_model(m)
    p3 = os.path.join(tmp, "c1d.onnx"); onnx.save(m, p3)
    got3, _, inp3, out3 = _run_conv1d(p3, x3)
    ref3 = _ref_conv1d(x3, w3, b3, pads=(1, 1))
    err3 = float(np.max(np.abs(got3 - ref3)))
    check("conv1d N=2 shape/layout+numeric (max_abs=%.4g)" % err3,
          list(got3.shape) == [2, 3, 5] and inp3["logical_layout"] == "NCL"
          and out3["physical_layout"] == "NHWC" and err3 <= ATOL,
          "got=%s max_abs=%g" % (got3.shape, err3))

    # 9) ConvTranspose rank-4 N=2 (per-batch decomposition; was fail-closed with
    #    E_LOWERING "batch N=2" before batch-N ConvTranspose landed).
    xt = rng.standard_normal((2, 2, 4, 4), dtype=np.float32)
    wt = rng.standard_normal((2, 2, 3, 3), dtype=np.float32)
    bt = rng.standard_normal((2,), dtype=np.float32)
    node = helper.make_node("ConvTranspose", ["x", "w", "b"], ["y"], kernel_shape=[3, 3],
                            pads=[1, 1, 1, 1], strides=[1, 1])
    graph = helper.make_graph([node], "g",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2, 4, 4])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2, 4, 4])],
                              [numpy_helper.from_array(wt, "w"), numpy_helper.from_array(bt, "b")])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    onnx.checker.check_model(m)
    pt = os.path.join(tmp, "ct2d.onnx"); onnx.save(m, pt)
    got, _, inp, out_ent = _run_conv2d(pt, xt)
    ref = _ref_convtranspose2d(xt, wt, bt, pads=(1, 1, 1, 1), strides=(1, 1))
    err = float(np.max(np.abs(got - ref)))
    check("convtranspose N=2 shape/layout+numeric (max_abs=%.4g)" % err,
          list(got.shape) == [2, 2, 4, 4] and inp["logical_layout"] == "NCHW"
          and out_ent["physical_layout"] == "NHWC" and err <= ATOL,
          "got=%s max_abs=%g" % (got.shape, err))

    print("\nRESULT: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
