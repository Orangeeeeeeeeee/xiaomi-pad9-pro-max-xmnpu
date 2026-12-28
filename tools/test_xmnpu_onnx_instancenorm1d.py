#!/usr/bin/env python3
"""P1 Stage A: ONNX InstanceNormalization rank-3 NCL (1-D) host-lowering regression.

Scope: rank-3 NCL [N,C,L] f16 InstanceNormalization inference (opset 13-17,
static shape, N>=1, single output Y).  scale/B are constant [C] tensors whose
dtype follows the graph input dtype (importer/IR constraint); epsilon defaults
to 1e-5 (opset 13-15 schema has no epsilon attribute; opset 16+ carries it).
The output is logically [N,C,L] and physically NHWC [N,1,L,Cp] (Cp=align16(C)).

Lowering lifts the 1-D NCL input to the rank-4 NHWC buffer [N,1,L,Cp] and runs
xmnpu_ops.instance_norm_f16 with H=1, W=L: its per-(n,c) f32 mean/var over
H*W=L is exactly the 1-D reduction over L, and the affine is the same constant
f16 scale/B pass as the rank-4 NCHW path (dense_f16_f32 -> f32 reduce/tree ->
piecewise rsqrt -> tile affine -> dense_f32_f16), so only the final store rounds
to f16.  No new ELF/kernel/runtime/plan ABI; rank-4 NCHW behaviour is unchanged
(the rank-3 path is bitwise identical to the rank-4 [N,C,1,L] path, verified
below).

Numeric references: (a) an independent numpy fp32 IN using the ONNX formula
y = (x - mean) / sqrt(var + eps) * scale + bias with biased (population) variance
over L, cast to f16; (b) onnx.reference.ReferenceEvaluator on the same model.
Comparison tolerance atol/rtol 2e-2 accounts for f16 rounding.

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


def expect_err(name, fn, codes):
    """Assert fn() raises XmnpuError with code in `codes` (fail-closed)."""
    try:
        fn()
    except XmnpuError as ex:
        ok = ex.code in codes
        check(name, ok, "code=%s msg=%s" % (ex.code, str(ex)[:120]))
        return
    except Exception as ex:  # noqa: BLE001
        check(name, False, "unexpected %s: %s" % (type(ex).__name__, str(ex)[:120]))
        return
    check(name, False, "no error raised (expected %s)" % (codes,))


def _save_model(path, nodes, inputs, outputs, inits, opset=17, validate=True):
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(arr), name=nm) for nm, arr in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    if validate:
        onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def _ref_in(x, scale, bias, eps):
    """Independent numpy fp32 InstanceNormalization reference.

    Per-(n,c) mean and biased (population) variance over L, then
    y = (x - mean) / sqrt(var + eps) * scale + bias.  Matches the ONNX
    InstanceNormalization spec and the importer's fold reference.
    """
    x = np.asarray(x, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32).reshape(1, -1, 1)
    bias = np.asarray(bias, dtype=np.float32).reshape(1, -1, 1)
    mu = x.mean(axis=2, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=2, keepdims=True)
    y = (x - mu) / np.sqrt(var + np.float32(eps)) * scale + bias
    return y.astype(np.float32)


def _in_params(rng, C):
    scale = (rng.standard_normal(C) * 0.5 + 1.0).astype(np.float32)
    bias = (rng.standard_normal(C) * 0.3).astype(np.float32)
    return scale, bias


def _make_in_model(tmp, x_shape, params, eps=None, tag="in1d", x_dtype=TensorProto.FLOAT,
                   out_shape=None, validate=True, opset=17):
    """Build a rank-3 NCL InstanceNormalization model.  eps=None omits the
    epsilon attribute (opset 13-15 schema has none; importer defaults 1e-5)."""
    N, C, Ln = x_shape
    scale, bias = params
    attrs = {} if eps is None else {"epsilon": float(eps)}
    nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], **attrs)
    outs = [("y", out_shape[0] if out_shape else x_dtype, out_shape[1] if out_shape else x_shape)]
    return _save_model(
        os.path.join(tmp, tag + ".onnx"), [nd],
        [("x", x_dtype, x_shape)], outs,
        {"scale": scale, "B": bias},
        validate=validate, opset=opset,
    )


def _run_in1d(model_path, x, in_name="x"):
    """Import + lower + interpret a rank-3 NCL IN model; return logical NCL f32 output."""
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"][in_name]
    out_ent = list(res.io_layout["outputs"].values())[0]
    # Stage A contract: rank-3 NCL logical <-> NHWC [N,1,L,Cp] physical.
    assert inp["logical_layout"] == "NCL", inp
    assert inp["physical_layout"] == "NHWC", inp
    assert out_ent["logical_layout"] == "NCL", out_ent
    assert out_ent["physical_layout"] == "NHWC", out_ent
    N, C, Ln = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((N, 1, Ln, Cp), dtype=np.float16)
    phys[:, 0, :, :C] = np.asarray(x, dtype=np.float16).transpose(0, 2, 1)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_ent["buffer"]]
    out_arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    No, Co, Lo = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = out_arr[:No * 1 * Lo * CpO].reshape(No, 1, Lo, CpO)
    out_ncl = out_phys[:, 0, :, :Co].transpose(0, 2, 1).reshape(No, Co, Lo)
    return out_ncl, res, inp, out_ent


def _ref_eval(model_path, x):
    """Run the same ONNX model through onnx.reference.ReferenceEvaluator."""
    from onnx.reference import ReferenceEvaluator
    m = onnx.load(model_path)
    rt = ReferenceEvaluator(m)
    return rt.run(None, {"x": np.asarray(x)})[0]


def _max_err(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) if a.size else 0.0


def _conv1d_ref(x, w, b):
    """Independent numpy fp32 Conv1d (stride 1, same pad both sides) reference."""
    N, C, L = x.shape
    OC, _, K = w.shape
    pad = (K - 1) // 2
    xp = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (pad, pad)))
    yc = np.zeros((N, OC, L), np.float32)
    for n in range(N):
        for oc in range(OC):
            for ic in range(C):
                for k in range(K):
                    yc[n, oc] += xp[n, ic, k:k + L] * w[oc, ic, k]
    yc += b.reshape(1, -1, 1)
    return yc


def main():
    tmp = tempfile.mkdtemp(prefix="in1d_")
    try:
        rng = np.random.default_rng(20261228)

        # ---- positive: basic N=1, C=5 (Cp=16 non-aligned), L=3, default eps --
        N, C, Ln = 1, 5, 3
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _in_params(rng, C)
        pth = _make_in_model(tmp, (N, C, Ln), p, eps=None, tag="basic", opset=13)
        got, res, inp, out_ent = _run_in1d(pth, x)
        ref = _ref_in(x, *p, eps=1e-5)
        check("basic N=1 C=5 L=3 shape", got.shape == (N, C, Ln), str(got.shape))
        check("basic io NCL/NHWC", inp["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC")
        check("basic Cp>C padding", int(inp["channel_pad"]) == 16 and int(inp["channel_logical"]) == 5,
              "Cp=%s C=%s" % (inp["channel_pad"], inp["channel_logical"]))
        check("basic numeric (numpy ref)", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))
        re_out = _ref_eval(pth, x)
        check("basic numeric (ReferenceEvaluator)", _max_err(got, re_out) < 2e-2,
              "max_err=%g" % _max_err(got, re_out))

        # ---- positive: N=2, C=8 (Cp==C aligned), L=7, eps=1e-3 (opset 17) ----
        N, C, Ln = 2, 8, 7
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _in_params(rng, C)
        pth = _make_in_model(tmp, (N, C, Ln), p, eps=1e-3, tag="n2_aligned", opset=17)
        got, res, inp, out_ent = _run_in1d(pth, x)
        ref = _ref_in(x, *p, eps=1e-3)
        check("N=2 C=8(L=7) Cp=16 (align16, Cp>C)", int(inp["channel_pad"]) == 16, str(inp["channel_pad"]))
        check("N=2 C=8 L=7 numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))
        re_out = _ref_eval(pth, x)
        check("N=2 C=8 L=7 ReferenceEvaluator", _max_err(got, re_out) < 2e-2,
              "max_err=%g" % _max_err(got, re_out))

        # ---- positive: C=16 (Cp==C aligned), L=3 ----------------------------
        N, C, Ln = 1, 16, 3
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _in_params(rng, C)
        pth = _make_in_model(tmp, (N, C, Ln), p, eps=1e-5, tag="c16", opset=17)
        got, res, inp, out_ent = _run_in1d(pth, x)
        ref = _ref_in(x, *p, eps=1e-5)
        check("C=16 Cp==C", int(inp["channel_pad"]) == 16, str(inp["channel_pad"]))
        check("C=16 L=3 numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: C=17 (Cp=32 non-aligned), L=7 ------------------------
        N, C, Ln = 2, 17, 7
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _in_params(rng, C)
        pth = _make_in_model(tmp, (N, C, Ln), p, eps=1e-2, tag="c17", opset=17)
        got, res, inp, out_ent = _run_in1d(pth, x)
        ref = _ref_in(x, *p, eps=1e-2)
        check("C=17 Cp=32", int(inp["channel_pad"]) == 32 and int(inp["channel_logical"]) == 17,
              "Cp=%s C=%s" % (inp["channel_pad"], inp["channel_logical"]))
        check("C=17 L=7 numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))
        re_out = _ref_eval(pth, x)
        check("C=17 L=7 ReferenceEvaluator", _max_err(got, re_out) < 2e-2,
              "max_err=%g" % _max_err(got, re_out))

        # ---- positive: L variations (1, 3, 7, 33) ---------------------------
        for Ln in (1, 3, 7, 33):
            N, C = 1, 4
            x = rng.standard_normal((N, C, Ln)).astype(np.float32)
            p = _in_params(rng, C)
            pth = _make_in_model(tmp, (N, C, Ln), p, eps=1e-5, tag="len%d" % Ln, opset=17)
            got, res, inp, out_ent = _run_in1d(pth, x)
            ref = _ref_in(x, *p, eps=1e-5)
            check("L=%d numeric" % Ln, _max_err(got, ref.astype(np.float16)) < 2e-2,
                  "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: epsilon variations (default 1e-5, explicit, large) ----
        for eps, opset in ((None, 13), (1e-5, 17), (0.1, 17), (1e-2, 16)):
            N, C, Ln = 1, 4, 5
            x = rng.standard_normal((N, C, Ln)).astype(np.float32)
            p = _in_params(rng, C)
            eff = 1e-5 if eps is None else eps
            pth = _make_in_model(tmp, (N, C, Ln), p, eps=eps, tag="eps%s_o%d" % (eps, opset),
                                 opset=opset)
            got, res, inp, out_ent = _run_in1d(pth, x)
            ref = _ref_in(x, *p, eps=eff)
            check("eps=%s opset=%d numeric" % (eps, opset),
                  _max_err(got, ref.astype(np.float16)) < 2e-2,
                  "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: f16 graph-input dtype (x/scale/B all FLOAT16) --------
        N, C, Ln = 1, 4, 5
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = tuple(a.astype(np.float16) for a in _in_params(rng, C))
        pth = _make_in_model(tmp, (N, C, Ln), p, eps=1e-5, tag="f16in",
                             x_dtype=TensorProto.FLOAT16, opset=17)
        got, res, inp, out_ent = _run_in1d(pth, x)
        ref = _ref_in(x, *[a.astype(np.float32) for a in p], eps=1e-5)
        check("f16 graph-input numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: negative / mixed / extreme values (f16 saturation) ---
        N, C, Ln = 1, 4, 5
        x = np.zeros((N, C, Ln), np.float32)
        x[0, 0] = [-1000.0, 1000.0, -0.001, 0.001, 65000.0]
        x[0, 1] = [0.5, -0.5, 1e-4, -1e-4, 30000.0]
        x[0, 2] = [-65000.0, 0.0, 123.0, -123.0, 0.25]
        x[0, 3] = [1e-6, -1e-6, 500.0, -500.0, 60000.0]
        p = _in_params(rng, C)
        p = (p[0] * np.array([1, -1, 1, -1], np.float32),
             p[1] * np.array([-1, 1, -1, 1], np.float32))
        pth = _make_in_model(tmp, (N, C, Ln), p, eps=1e-5, tag="extreme", opset=17)
        got, res, inp, out_ent = _run_in1d(pth, x)
        ref = _ref_in(x, *p, eps=1e-5)
        ref16 = ref.astype(np.float16).astype(np.float32)
        gotf = got.astype(np.float32)
        finite = np.isfinite(ref16)
        err = float(np.abs(gotf[finite] - ref16[finite]).max()) if finite.any() else 0.0
        check("extreme/negative values", err < 2.0, "max_err=%g" % err)

        # ---- positive: rank-3 NCL vs rank-4 NCHW [N,C,1,L] bitwise parity ---
        N, C, Ln = 2, 4, 5
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _in_params(rng, C)
        # rank-3 NCL [N,C,L]
        pth3 = _make_in_model(tmp, (N, C, Ln), p, eps=1e-5, tag="parity3", opset=17)
        g3 = import_onnx(pth3, fold_constants=True, verify=True)
        res3 = L.lower_graph(g3, precision="f16")
        inp3 = res3.io_layout["inputs"]["x"]
        out3 = list(res3.io_layout["outputs"].values())[0]
        Cp = int(inp3["channel_pad"])
        phys = np.zeros((N, 1, Ln, Cp), np.float16)
        phys[:, 0, :, :C] = x.astype(np.float16).transpose(0, 2, 1)
        ir3 = copy.deepcopy(res3.legacy_ir)
        for it in ir3["inputs"]:
            if it["name"] == inp3["buffer"]:
                it["init"] = "hex:" + phys.tobytes().hex()
        env3 = GC.interpret(ir3, GC.compile_graph(ir3))
        phys3 = np.frombuffer(env3[out3["buffer"]], np.float16)[:N * 1 * Ln * Cp].reshape(N, 1, Ln, Cp)
        # rank-4 NCHW [N,C,1,L] (same lifted geometry)
        nd4 = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=1e-5)
        pth4 = _save_model(os.path.join(tmp, "parity4.onnx"), [nd4],
                           [("x", TensorProto.FLOAT, [N, C, 1, Ln])],
                           [("y", TensorProto.FLOAT, [N, C, 1, Ln])],
                           {"scale": p[0], "B": p[1]}, opset=17)
        g4 = import_onnx(pth4, fold_constants=True, verify=True)
        res4 = L.lower_graph(g4, precision="f16")
        inp4 = res4.io_layout["inputs"]["x"]
        out4 = list(res4.io_layout["outputs"].values())[0]
        Cp4 = int(inp4["channel_pad"])
        phys4_in = np.zeros((N, 1, Ln, Cp4), np.float16)
        phys4_in[:, 0, :, :C] = x.astype(np.float16).transpose(0, 2, 1)
        ir4 = copy.deepcopy(res4.legacy_ir)
        for it in ir4["inputs"]:
            if it["name"] == inp4["buffer"]:
                it["init"] = "hex:" + phys4_in.tobytes().hex()
        env4 = GC.interpret(ir4, GC.compile_graph(ir4))
        phys4 = np.frombuffer(env4[out4["buffer"]], np.float16)[:N * 1 * Ln * Cp4].reshape(N, 1, Ln, Cp4)
        check("rank-3 vs rank-4 bitwise identical", np.array_equal(phys3, phys4),
              "physical buffers differ")

        # ---- positive: Conv1d -> IN -> Relu chain ---------------------------
        N, C, Ln = 2, 4, 6
        OC, K = 3, 3
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        w = (rng.standard_normal((OC, C, K)) * 0.4).astype(np.float32)
        b = (rng.standard_normal(OC) * 0.2).astype(np.float32)
        p = _in_params(rng, OC)
        nd_c = helper.make_node("Conv", ["x", "w", "b"], ["yc"], kernel_shape=[K], strides=[1], pads=[1, 1])
        nd_in = helper.make_node("InstanceNormalization", ["yc", "scale", "B"], ["yi"], epsilon=1e-5)
        nd_relu = helper.make_node("Relu", ["yi"], ["y"])
        pth = _save_model(os.path.join(tmp, "conv_in_relu.onnx"), [nd_c, nd_in, nd_relu],
                          [("x", TensorProto.FLOAT, [N, C, Ln])],
                          [("y", TensorProto.FLOAT, [N, OC, Ln])],
                          {"w": w, "b": b, "scale": p[0], "B": p[1]}, opset=17)
        g = import_onnx(pth, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        inp = res.io_layout["inputs"]["x"]
        out_ent = list(res.io_layout["outputs"].values())[0]
        Nn, Cn, Lnn = [int(d) for d in inp["logical_shape"]]
        Cp = int(inp["channel_pad"])
        phys = np.zeros((Nn, 1, Lnn, Cp), np.float16)
        phys[:, 0, :, :Cn] = x.astype(np.float16).transpose(0, 2, 1)
        ir = copy.deepcopy(res.legacy_ir)
        for it in ir["inputs"]:
            if it["name"] == inp["buffer"]:
                it["init"] = "hex:" + phys.tobytes().hex()
        env = GC.interpret(ir, GC.compile_graph(ir))
        got = np.frombuffer(env[out_ent["buffer"]], np.float16)[:Nn * 1 * Lnn * Cp].reshape(Nn, 1, Lnn, Cp)
        got = got[:, 0, :, :OC].transpose(0, 2, 1).reshape(Nn, OC, Lnn)
        yc = _conv1d_ref(x, w, b)
        yi = _ref_in(yc, *p, eps=1e-5)
        ref = np.maximum(yi, 0.0)
        check("Conv1d->IN->Relu numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: Conv1d -> IN -> Add chain ----------------------------
        N, C, Ln = 2, 4, 6
        OC, K = 3, 3
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        w = (rng.standard_normal((OC, C, K)) * 0.4).astype(np.float32)
        b = (rng.standard_normal(OC) * 0.2).astype(np.float32)
        p = _in_params(rng, OC)
        addk = (rng.standard_normal((OC,)) * 0.1).astype(np.float32)
        nd_c = helper.make_node("Conv", ["x", "w", "b"], ["yc"], kernel_shape=[K], strides=[1], pads=[1, 1])
        nd_in = helper.make_node("InstanceNormalization", ["yc", "scale", "B"], ["yi"], epsilon=1e-5)
        nd_add = helper.make_node("Add", ["yi", "addk"], ["y"])
        pth = _save_model(os.path.join(tmp, "conv_in_add.onnx"), [nd_c, nd_in, nd_add],
                          [("x", TensorProto.FLOAT, [N, C, Ln])],
                          [("y", TensorProto.FLOAT, [N, OC, Ln])],
                          {"w": w, "b": b, "scale": p[0], "B": p[1], "addk": addk.reshape(OC, 1)},
                          opset=17)
        g = import_onnx(pth, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        inp = res.io_layout["inputs"]["x"]
        out_ent = list(res.io_layout["outputs"].values())[0]
        Nn, Cn, Lnn = [int(d) for d in inp["logical_shape"]]
        Cp = int(inp["channel_pad"])
        phys = np.zeros((Nn, 1, Lnn, Cp), np.float16)
        phys[:, 0, :, :Cn] = x.astype(np.float16).transpose(0, 2, 1)
        ir = copy.deepcopy(res.legacy_ir)
        for it in ir["inputs"]:
            if it["name"] == inp["buffer"]:
                it["init"] = "hex:" + phys.tobytes().hex()
        env = GC.interpret(ir, GC.compile_graph(ir))
        got = np.frombuffer(env[out_ent["buffer"]], np.float16)[:Nn * 1 * Lnn * Cp].reshape(Nn, 1, Lnn, Cp)
        got = got[:, 0, :, :OC].transpose(0, 2, 1).reshape(Nn, OC, Lnn)
        yc = _conv1d_ref(x, w, b)
        yi = _ref_in(yc, *p, eps=1e-5)
        ref = yi + addk.reshape(1, -1, 1)
        check("Conv1d->IN->Add numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: Conv1d -> IN -> BN1d chain (standalone BN after IN) --
        N, C, Ln = 2, 4, 6
        OC, K = 3, 3
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        w = (rng.standard_normal((OC, C, K)) * 0.4).astype(np.float32)
        b = (rng.standard_normal(OC) * 0.2).astype(np.float32)
        p = _in_params(rng, OC)
        bn_p = ((rng.standard_normal(OC) * 0.5 + 1.0).astype(np.float32),
                (rng.standard_normal(OC) * 0.3).astype(np.float32),
                (rng.standard_normal(OC) * 0.2).astype(np.float32),
                (np.abs(rng.standard_normal(OC)) + 0.1).astype(np.float32))
        nd_c = helper.make_node("Conv", ["x", "w", "b"], ["yc"], kernel_shape=[K], strides=[1], pads=[1, 1])
        nd_in = helper.make_node("InstanceNormalization", ["yc", "scale", "B"], ["yi"], epsilon=1e-5)
        nd_bn = helper.make_node("BatchNormalization", ["yi", "bs", "bb", "bm", "bv"], ["y"], epsilon=1e-5)
        pth = _save_model(os.path.join(tmp, "conv_in_bn.onnx"), [nd_c, nd_in, nd_bn],
                          [("x", TensorProto.FLOAT, [N, C, Ln])],
                          [("y", TensorProto.FLOAT, [N, OC, Ln])],
                          {"w": w, "b": b, "scale": p[0], "B": p[1],
                           "bs": bn_p[0], "bb": bn_p[1], "bm": bn_p[2], "bv": bn_p[3]}, opset=17)
        g = import_onnx(pth, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        inp = res.io_layout["inputs"]["x"]
        out_ent = list(res.io_layout["outputs"].values())[0]
        Nn, Cn, Lnn = [int(d) for d in inp["logical_shape"]]
        Cp = int(inp["channel_pad"])
        phys = np.zeros((Nn, 1, Lnn, Cp), np.float16)
        phys[:, 0, :, :Cn] = x.astype(np.float16).transpose(0, 2, 1)
        ir = copy.deepcopy(res.legacy_ir)
        for it in ir["inputs"]:
            if it["name"] == inp["buffer"]:
                it["init"] = "hex:" + phys.tobytes().hex()
        env = GC.interpret(ir, GC.compile_graph(ir))
        got = np.frombuffer(env[out_ent["buffer"]], np.float16)[:Nn * 1 * Lnn * Cp].reshape(Nn, 1, Lnn, Cp)
        got = got[:, 0, :, :OC].transpose(0, 2, 1).reshape(Nn, OC, Lnn)
        yc = _conv1d_ref(x, w, b)
        yi = _ref_in(yc, *p, eps=1e-5)
        # BN inference reference uses the RUNNING mean/var (bn_p[2], bn_p[3]),
        # not statistics recomputed from yi: (yi-mean)/sqrt(var+eps)*scale+bias.
        ref = ((yi - bn_p[2].reshape(1, -1, 1))
               / np.sqrt(bn_p[3].reshape(1, -1, 1) + np.float32(1e-5))
               * bn_p[0].reshape(1, -1, 1) + bn_p[1].reshape(1, -1, 1))
        check("Conv1d->IN->BN1d numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: GAP rank-3 [N,C,1] -> IN (rank-3 GAP convention) -----
        N, C, Ln = 2, 4, 6
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _in_params(rng, C)
        nd_gap = helper.make_node("GlobalAveragePool", ["x"], ["yg"])
        nd_in = helper.make_node("InstanceNormalization", ["yg", "scale", "B"], ["y"], epsilon=1e-5)
        pth = _save_model(os.path.join(tmp, "gap_in.onnx"), [nd_gap, nd_in],
                          [("x", TensorProto.FLOAT, [N, C, Ln])],
                          [("y", TensorProto.FLOAT, [N, C, 1])],
                          {"scale": p[0], "B": p[1]}, opset=17)
        g = import_onnx(pth, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        inp = res.io_layout["inputs"]["x"]
        out_ent = list(res.io_layout["outputs"].values())[0]
        Nn, Cn, Lnn = [int(d) for d in inp["logical_shape"]]
        Cp = int(inp["channel_pad"])
        phys = np.zeros((Nn, 1, Lnn, Cp), np.float16)
        phys[:, 0, :, :Cn] = x.astype(np.float16).transpose(0, 2, 1)
        ir = copy.deepcopy(res.legacy_ir)
        for it in ir["inputs"]:
            if it["name"] == inp["buffer"]:
                it["init"] = "hex:" + phys.tobytes().hex()
        env = GC.interpret(ir, GC.compile_graph(ir))
        got = np.frombuffer(env[out_ent["buffer"]], np.float16)[:Nn * 1 * 1 * Cp].reshape(Nn, 1, 1, Cp)
        got = got[:, 0, :, :Cn].transpose(0, 2, 1).reshape(Nn, Cn, 1)
        yg = x.mean(axis=2, keepdims=True)
        ref = _ref_in(yg, *p, eps=1e-5)
        check("GAP->IN io NCL [N,C,1]", out_ent["logical_layout"] == "NCL" and out_ent["logical_shape"] == [N, C, 1],
              str(out_ent["logical_shape"]))
        check("GAP->IN numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: IN -> IN chain (both rank-3 NCL) ---------------------
        N, C, Ln = 2, 4, 5
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p1 = _in_params(rng, C)
        p2 = _in_params(rng, C)
        nd1 = helper.make_node("InstanceNormalization", ["x", "s1", "B1"], ["ya"], epsilon=1e-5)
        nd2 = helper.make_node("InstanceNormalization", ["ya", "s2", "B2"], ["y"], epsilon=1e-5)
        pth = _save_model(os.path.join(tmp, "chain_in.onnx"), [nd1, nd2],
                          [("x", TensorProto.FLOAT, [N, C, Ln])],
                          [("y", TensorProto.FLOAT, [N, C, Ln])],
                          {"s1": p1[0], "B1": p1[1], "s2": p2[0], "B2": p2[1]}, opset=17)
        g = import_onnx(pth, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        inp = res.io_layout["inputs"]["x"]
        out_ent = list(res.io_layout["outputs"].values())[0]
        Nn, Cn, Lnn = [int(d) for d in inp["logical_shape"]]
        Cp = int(inp["channel_pad"])
        phys = np.zeros((Nn, 1, Lnn, Cp), np.float16)
        phys[:, 0, :, :Cn] = x.astype(np.float16).transpose(0, 2, 1)
        ir = copy.deepcopy(res.legacy_ir)
        for it in ir["inputs"]:
            if it["name"] == inp["buffer"]:
                it["init"] = "hex:" + phys.tobytes().hex()
        env = GC.interpret(ir, GC.compile_graph(ir))
        got = np.frombuffer(env[out_ent["buffer"]], np.float16)[:Nn * 1 * Lnn * Cp].reshape(Nn, 1, Lnn, Cp)
        got = got[:, 0, :, :Cn].transpose(0, 2, 1).reshape(Nn, Cn, Lnn)
        y1 = _ref_in(x, *p1, eps=1e-5)
        y2 = _ref_in(y1, *p2, eps=1e-5)
        check("IN->IN chain numeric", _max_err(got, y2.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, y2.astype(np.float16)))

        # ---- positive: io_entry pack_input/unpack_output roundtrip ----------
        N, C, Ln = 3, 5, 7
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _in_params(rng, C)
        pth = _make_in_model(tmp, (N, C, Ln), p, eps=1e-5, tag="packrt", opset=17)
        g = import_onnx(pth, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        inp = res.io_layout["inputs"]["x"]
        out_ent = list(res.io_layout["outputs"].values())[0]
        packed = L.pack_input(inp, x)
        check("pack_input byte size", len(packed) == N * 1 * Ln * int(inp["channel_pad"]) * 2,
              "len=%d" % len(packed))
        ir = copy.deepcopy(res.legacy_ir)
        for it in ir["inputs"]:
            if it["name"] == inp["buffer"]:
                it["init"] = "hex:" + packed.tobytes().hex()
        env = GC.interpret(ir, GC.compile_graph(ir))
        raw = np.frombuffer(env[out_ent["buffer"]], dtype=np.uint8)
        logical = L.unpack_output(out_ent, raw)
        check("unpack_output shape/dtype", logical.shape == (N, C, Ln) and logical.dtype == np.float32,
              "%s %s" % (logical.shape, logical.dtype))
        ref = _ref_in(x, *p, eps=1e-5)
        check("pack/unpack roundtrip numeric", _max_err(logical, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(logical, ref.astype(np.float16)))

        # ---- negatives: fail-closed structured errors -----------------------
        C = 4
        base_inits = {"scale": np.ones(C, np.float32), "B": np.zeros(C, np.float32)}

        # rank-2 (importer rejects rank<3)
        def _rank2():
            nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_r2.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [2, C])],
                        [("y", TensorProto.FLOAT, [2, C])], base_inits)
            g = import_onnx(os.path.join(tmp, "neg_r2.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg rank-2", _rank2, ("E_SHAPE_INFER", "E_LOWERING"))

        # rank-5 (lowering rank-4 path rejects)
        def _rank5():
            nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_r5.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 2, 3, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 2, 3, 5])], base_inits)
            g = import_onnx(os.path.join(tmp, "neg_r5.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg rank-5", _rank5, ("E_LOWERING", "E_SHAPE_INFER"))

        # NLC rank-3 illegal layout (Add -> IN; importer treats dim1 as C)
        def _nlcin():
            Nn, Lc, Cc = 2, 5, 4
            const = (rng.standard_normal((Nn, Lc, Cc)) * 0.1).astype(np.float32)
            inits = {"k": const, "scale": np.ones(Lc, np.float32), "B": np.zeros(Lc, np.float32)}
            nd_add = helper.make_node("Add", ["x", "k"], ["xa"])
            nd_in = helper.make_node("InstanceNormalization", ["xa", "scale", "B"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_nlcin.onnx"), [nd_add, nd_in],
                        [("x", TensorProto.FLOAT, [Nn, Lc, Cc])],
                        [("y", TensorProto.FLOAT, [Nn, Lc, Cc])], inits)
            g = import_onnx(os.path.join(tmp, "neg_nlcin.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg NLC rank-3 layout", _nlcin, ("E_LOWERING",))

        # dynamic shape
        def _dyn():
            nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_dyn.onnx"), [nd],
                        [("x", TensorProto.FLOAT, ["N_dyn", "C_dyn", "L_dyn"])],
                        [("y", TensorProto.FLOAT, ["N_dyn", "C_dyn", "L_dyn"])], base_inits)
            g = import_onnx(os.path.join(tmp, "neg_dyn.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg dynamic shape", _dyn, ("E_DYNAMIC_SHAPE", "E_GRAPH"))

        # f64 input dtype
        def _f64():
            inits = {"scale": np.ones(C, np.float64), "B": np.zeros(C, np.float64)}
            nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_f64.onnx"), [nd],
                        [("x", TensorProto.DOUBLE, [1, C, 5])],
                        [("y", TensorProto.DOUBLE, [1, C, 5])], inits)
            g = import_onnx(os.path.join(tmp, "neg_f64.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg f64 input", _f64, ("E_LOWERING",))

        # scale wrong length
        def _badlen():
            inits = {"scale": np.ones(C + 1, np.float32), "B": np.zeros(C, np.float32)}
            nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_badlen.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 5])], inits)
            g = import_onnx(os.path.join(tmp, "neg_badlen.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg scale wrong length", _badlen, ("E_SHAPE_INFER",))

        # scale dtype mismatch (input f32, scale f64)
        def _dtmismatch():
            inits = {"scale": np.ones(C, np.float64), "B": np.zeros(C, np.float32)}
            nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_dtmismatch.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 5])], inits)
            g = import_onnx(os.path.join(tmp, "neg_dtmismatch.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg scale dtype mismatch", _dtmismatch, ("E_DTYPE",))

        # non-const scale (graph input)
        def _nonconst():
            inits = {"B": np.zeros(C, np.float32)}
            nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_nonconst.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5]), ("scale", TensorProto.FLOAT, [C])],
                        [("y", TensorProto.FLOAT, [1, C, 5])], inits)
            g = import_onnx(os.path.join(tmp, "neg_nonconst.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg non-const scale", _nonconst, ("E_LOWERING",))

        # epsilon < 0 (importer rejects)
        def _negeps():
            nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=-1.0)
            _save_model(os.path.join(tmp, "neg_eps.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 5])], base_inits)
            g = import_onnx(os.path.join(tmp, "neg_eps.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg epsilon<0", _negeps, ("E_ATTR_VALUE",))

        # epsilon == 0 (lowering rejects: must be > 0)
        def _zeroeps():
            nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=0.0)
            _save_model(os.path.join(tmp, "neg_zeroeps.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 5])], base_inits)
            g = import_onnx(os.path.join(tmp, "neg_zeroeps.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg epsilon==0", _zeroeps, ("E_LOWERING",))

        # wrong declared output shape
        def _badshape():
            nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_badshape.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 6])], base_inits)
            g = import_onnx(os.path.join(tmp, "neg_badshape.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg wrong output shape", _badshape, ("E_SHAPE_INFER",))

        # oversized tensor (dense-cvt dispatch limit N*L*Cp > 512*65535)
        def _oversize():
            # C=512 -> Cp=512; N=1, L=65536 -> 1*65536*512 = 33554432 > 33553920
            nd = helper.make_node("InstanceNormalization", ["x", "scale", "B"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_oversize.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, 512, 65536])],
                        [("y", TensorProto.FLOAT, [1, 512, 65536])],
                        {"scale": np.ones(512, np.float32), "B": np.zeros(512, np.float32)})
            g = import_onnx(os.path.join(tmp, "neg_oversize.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg oversized tensor", _oversize, ("E_LOWERING",))

        print("\n%d passed, %d failed" % (PASS, FAIL))
        return 0 if FAIL == 0 else 1
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())