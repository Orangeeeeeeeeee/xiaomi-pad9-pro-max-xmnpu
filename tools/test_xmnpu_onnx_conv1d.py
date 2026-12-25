#!/usr/bin/env python3
"""P1 Stage A (+ Stage C batch extension): ONNX Conv1d (rank-3 NCL) host-lowering regression.

Scope (Round67 Stage A; Stage C adds N>1 per-batch decomposition): Conv rank-3
NCL, f16, N>=1, static shape, const weights/bias, auto_pad=NOTSET.
Geometries covered here: basic k=3/pad=1, stride=2, dilation=2, asymmetric
pads, group/depthwise, non-square-as-1D kernel lengths, bias/no-bias, N=2.

Lowering lifts 1-D NCL [N,C,L] to NCHW [N,C,1,L] / physical NHWC [N,1,L,Cp]
inside xmnpu_lowering (no graph-semantic reshape).  Numeric reference is an
independent numpy fp32 Conv1d; comparison is run through the lowered legacy
xkg IR interpreted by xmnpu_graph_compiler (f16 path), so tolerance accounts
for f16 rounding (atol 2e-2, rtol 2e-2).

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
from xmnpu_ir import XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PASS = 0
FAIL = 0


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


def _ref_conv1d(x, w, b, *, stride=1, dilation=1, pads=(0, 0), group=1):
    # x [N,C,L], w [OC,C/G,K], b [OC] or None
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


def _ref_convtranspose1d(x, w, b=None, *, stride=1, dilation=1, pads=(0, 0),
                         group=1, output_padding=0):
    # Independent ONNX ConvTranspose1d reference (fp64 scatter-add).
    # x [N,C,L], w [C, M/group, K], b [M] or None -> [N, M, OL] fp32.
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    N, C, Lx = x.shape
    Cw, ocg, K = w.shape
    assert Cw == C and C % group == 0
    pl, pr = [int(p) for p in pads]
    OL = stride * (Lx - 1) + int(output_padding) + dilation * (K - 1) + 1 - pl - pr
    M = ocg * group
    icg = C // group
    y = np.zeros((N, M, OL), dtype=np.float64)
    for n in range(N):
        for g in range(group):
            c0 = g * icg
            o0 = g * ocg
            for ic in range(icg):
                for ix in range(Lx):
                    xv = x[n, c0 + ic, ix]
                    for k in range(K):
                        ox = ix * stride - pl + k * dilation
                        if ox < 0 or ox >= OL:
                            continue
                        y[n, o0:o0 + ocg, ox] += xv * w[c0 + ic, :, k]
    if b is not None:
        y += np.asarray(b, dtype=np.float64).reshape(1, M, 1)
    return y.astype(np.float32)


def _run_conv1d(model_path, x):
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["x"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    in_buf = inp["buffer"]
    out_buf = out_ent["buffer"]
    # Stage A contract: rank-3 NCL logical <-> NHWC [N,1,L,Cp] physical.
    assert inp["logical_layout"] == "NCL"
    assert inp["physical_layout"] == "NHWC"
    assert out_ent["logical_layout"] == "NCL"
    assert out_ent["physical_layout"] == "NHWC"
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


def _make_conv1d_model(tmp, *, x_shape, w, b=None, stride=1, dilation=1, pads=(0, 0), group=1,
                       kernel_shape=None, auto_pad="NOTSET"):
    N, C, Lx = x_shape
    OC, Cg, K = w.shape
    attrs = dict(dilations=[int(dilation)], group=int(group),
                 kernel_shape=[int(kernel_shape or K)], strides=[int(stride)])
    if auto_pad != "NOTSET":
        attrs["auto_pad"] = auto_pad
    else:
        attrs["pads"] = [int(pads[0]), int(pads[1])]
    ins = ["x", "w"] + (["b"] if b is not None else [])
    node = helper.make_node("Conv", ins, ["y"], **attrs)
    inits = {"w": np.asarray(w, np.float32)}
    if b is not None:
        inits["b"] = np.asarray(b, np.float32)
    # compute output L
    pl, pr = pads
    OL = (Lx + pl + pr - dilation * (K - 1) - 1) // stride + 1
    return _save_model(
        os.path.join(tmp, "m.onnx"), [node],
        [("x", TensorProto.FLOAT, [N, C, Lx])],
        [("y", TensorProto.FLOAT, [N, OC, OL])],
        inits,
    )


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_conv1d_")
    rng = np.random.default_rng(0)

    # 1) basic k=3 pad=1 stride=1
    x = rng.standard_normal((1, 2, 5), dtype=np.float32)
    w = rng.standard_normal((3, 2, 3), dtype=np.float32)
    b = rng.standard_normal((3,), dtype=np.float32)
    p = _make_conv1d_model(tmp, x_shape=x.shape, w=w, b=b, pads=(1, 1))
    got, res, inp, out_ent = _run_conv1d(p, x)
    ref = _ref_conv1d(x, w, b, pads=(1, 1))
    check("conv1d basic shape/layout", list(got.shape) == [1, 3, 5] and inp["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC", "got=%s inp=%s out=%s" % (got.shape, inp, out_ent))
    check("conv1d basic numeric", np.max(np.abs(got - ref)) <= 2e-2, "max_abs=%g" % np.max(np.abs(got - ref)))

    # 2) stride=2 no pad
    x = rng.standard_normal((1, 1, 8), dtype=np.float32)
    w = rng.standard_normal((2, 1, 3), dtype=np.float32)
    b = np.zeros((2,), dtype=np.float32)
    p = _make_conv1d_model(tmp, x_shape=x.shape, w=w, b=b, stride=2, pads=(0, 0))
    got, _, _, _ = _run_conv1d(p, x)
    ref = _ref_conv1d(x, w, b, stride=2, pads=(0, 0))
    check("conv1d stride2 shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("conv1d stride2 numeric", np.max(np.abs(got - ref)) <= 2e-2, "max_abs=%g" % np.max(np.abs(got - ref)))

    # 3) dilation=2
    x = rng.standard_normal((1, 2, 9), dtype=np.float32)
    w = rng.standard_normal((2, 2, 3), dtype=np.float32)
    p = _make_conv1d_model(tmp, x_shape=x.shape, w=w, b=None, dilation=2, pads=(2, 2))
    got, _, _, _ = _run_conv1d(p, x)
    ref = _ref_conv1d(x, w, None, dilation=2, pads=(2, 2))
    check("conv1d dilation2 shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("conv1d dilation2 numeric", np.max(np.abs(got - ref)) <= 2e-2, "max_abs=%g" % np.max(np.abs(got - ref)))

    # 4) asymmetric pads
    x = rng.standard_normal((1, 1, 6), dtype=np.float32)
    w = rng.standard_normal((1, 1, 3), dtype=np.float32)
    b = np.array([0.25], dtype=np.float32)
    p = _make_conv1d_model(tmp, x_shape=x.shape, w=w, b=b, pads=(0, 2))
    got, _, _, _ = _run_conv1d(p, x)
    ref = _ref_conv1d(x, w, b, pads=(0, 2))
    check("conv1d asym pad shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("conv1d asym pad numeric", np.max(np.abs(got - ref)) <= 2e-2, "max_abs=%g" % np.max(np.abs(got - ref)))

    # 5) depthwise/group (group=C=OC)
    x = rng.standard_normal((1, 4, 7), dtype=np.float32)
    w = rng.standard_normal((4, 1, 3), dtype=np.float32)
    b = rng.standard_normal((4,), dtype=np.float32)
    p = _make_conv1d_model(tmp, x_shape=x.shape, w=w, b=b, pads=(1, 1), group=4)
    got, _, _, _ = _run_conv1d(p, x)
    ref = _ref_conv1d(x, w, b, pads=(1, 1), group=4)
    check("conv1d depthwise/group shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("conv1d depthwise/group numeric", np.max(np.abs(got - ref) ) <= 3e-2, "max_abs=%g" % np.max(np.abs(got - ref)))

    # 6) kernel size 1
    x = rng.standard_normal((1, 3, 6), dtype=np.float32)
    w = rng.standard_normal((5, 3, 1), dtype=np.float32)
    b = rng.standard_normal((5,), dtype=np.float32)
    p = _make_conv1d_model(tmp, x_shape=x.shape, w=w, b=b, pads=(0, 0), kernel_shape=1)
    got, _, _, _ = _run_conv1d(p, x)
    ref = _ref_conv1d(x, w, b, pads=(0, 0))
    check("conv1d k1 numeric", np.max(np.abs(got - ref)) <= 2e-2, "max_abs=%g" % np.max(np.abs(got - ref)))

    # 7) N>1 per-batch decomposition (Stage C): NCL layout preserved across batches
    x2 = rng.standard_normal((2, 2, 5), dtype=np.float32)
    w2 = rng.standard_normal((3, 2, 3), dtype=np.float32)
    b2 = rng.standard_normal((3,), dtype=np.float32)
    p = _make_conv1d_model(tmp, x_shape=x2.shape, w=w2, b=b2, pads=(1, 1))
    got2, _, inp2, out2 = _run_conv1d(p, x2)
    ref2 = _ref_conv1d(x2, w2, b2, pads=(1, 1))
    check("conv1d N=2 shape+numeric",
          list(got2.shape) == [2, 3, 5] and inp2["logical_layout"] == "NCL"
          and out2["physical_layout"] == "NHWC"
          and np.max(np.abs(got2 - ref2)) <= 2e-2,
          "got=%s max_abs=%g" % (got2.shape, np.max(np.abs(got2 - ref2))))

    # 8) ConvTranspose1d rank-3 N=1 now lowers numerically (Stage A ConvTranspose1d;
    #    was fail-closed E_LOWERING "rank-3 NCL output unsupported" before).
    x = rng.standard_normal((1, 2, 4), dtype=np.float32)
    w = rng.standard_normal((2, 2, 3), dtype=np.float32)
    gnode = helper.make_node("ConvTranspose", ["x", "w"], ["y"], kernel_shape=[3], pads=[1, 1])
    p = _save_model(os.path.join(tmp, "ct.onnx"), [gnode],
                    [("x", TensorProto.FLOAT, [1, 2, 4])], [("y", TensorProto.FLOAT, [1, 2, 4])],
                    {"w": w})
    got, _, inp, out_ent = _run_conv1d(p, x)
    ref = _ref_convtranspose1d(x, w, pads=(1, 1))
    err = float(np.max(np.abs(got - ref)))
    check("convtranspose1d rank3 N=1 numeric (max_abs=%.4g)" % err,
          list(got.shape) == [1, 2, 4] and inp["logical_layout"] == "NCL"
          and out_ent["logical_layout"] == "NCL" and err <= 2e-2,
          "got=%s ref=%s max_abs=%g" % (got.shape, ref.shape, err))

    print("\nRESULT: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
