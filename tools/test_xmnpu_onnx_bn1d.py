#!/usr/bin/env python3
"""P1 Stage A: ONNX BatchNormalization rank-3 NCL (1-D) host-lowering regression.

Scope: rank-3 NCL [N,C,L] f16 BatchNormalization inference (training_mode=0,
static shape, N>=1, single output Y).  scale/bias/mean/var are constant [C]
tensors whose dtype follows the graph input dtype (importer/IR constraint).
The output is logically [N,C,L] and physically NHWC [N,1,L,Cp] (Cp=align16(C)).

Lowering lifts the 1-D NCL input to the rank-4 NHWC buffer [N,1,L,Cp] and runs
the same f32 affine as the rank-4 path (dense_f16_f32 -> tile_mul_f32/tile_add_f32
-> dense_f32_f16, full32 broadcast vector tiled N*L times), so only the final
store rounds to f16.  No new ELF/kernel/runtime/plan ABI; rank-4 BN behaviour
(including its f32 double-rounding-free single-store semantics) is unchanged.

Numeric reference is an independent numpy fp32 BN using the inference formula
y = (x - mean) / sqrt(var + eps) * scale + bias, cast to f16; comparison runs
through the lowered legacy xkg IR interpreted by xmnpu_graph_compiler (f16
path), tolerance atol/rtol 2e-2 accounts for f16 rounding.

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


def _save_model(path, nodes, inputs, outputs, inits, opset=13, validate=True):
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


def _ref_bn(x, scale, bias, mean, var, eps):
    """Independent numpy fp32 BN inference reference: (x-mean)/sqrt(var+eps)*scale+bias."""
    x = np.asarray(x, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32).reshape(1, -1, 1)
    bias = np.asarray(bias, dtype=np.float32).reshape(1, -1, 1)
    mean = np.asarray(mean, dtype=np.float32).reshape(1, -1, 1)
    var = np.asarray(var, dtype=np.float32).reshape(1, -1, 1)
    y = (x - mean) / np.sqrt(var + np.float32(eps)) * scale + bias
    return y.astype(np.float32)


def _bn_params(rng, C):
    scale = (rng.standard_normal(C) * 0.5 + 1.0).astype(np.float32)
    bias = (rng.standard_normal(C) * 0.3).astype(np.float32)
    mean = (rng.standard_normal(C) * 0.2).astype(np.float32)
    var = (np.abs(rng.standard_normal(C)) + 0.1).astype(np.float32)
    return scale, bias, mean, var


def _make_bn1d_model(tmp, x_shape, params, eps=1e-5, tag="bn1d", x_dtype=TensorProto.FLOAT,
                     out_shape=None, validate=True):
    N, C, Ln = x_shape
    scale, bias, mean, var = params
    nd = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                          ["y"], epsilon=float(eps))
    outs = [("y", out_shape[0] if out_shape else x_dtype, out_shape[1] if out_shape else x_shape)]
    return _save_model(
        os.path.join(tmp, tag + ".onnx"), [nd],
        [("x", x_dtype, x_shape)], outs,
        {"scale": scale, "bias": bias, "mean": mean, "var": var},
        validate=validate,
    )


def _run_bn1d(model_path, x, in_name="x"):
    """Import + lower + interpret a rank-3 NCL BN model; return logical NCL f32 output."""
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


def _max_err(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) if a.size else 0.0


def main():
    tmp = tempfile.mkdtemp(prefix="bn1d_")
    try:
        rng = np.random.default_rng(20261226)

        # ---- positive: basic N=1, C=4 (Cp=16), L=5 ------------------------
        N, C, Ln = 1, 4, 5
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _bn_params(rng, C)
        pth = _make_bn1d_model(tmp, (N, C, Ln), p, tag="basic")
        got, res, inp, out_ent = _run_bn1d(pth, x)
        ref = _ref_bn(x, *p, eps=1e-5)
        check("basic N=1 C=4 L=5 shape", got.shape == (N, C, Ln), str(got.shape))
        check("basic io NCL/NHWC", inp["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC")
        check("basic numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: N=2, C=3 (Cp=16), L=7 ------------------------------
        N, C, Ln = 2, 3, 7
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _bn_params(rng, C)
        pth = _make_bn1d_model(tmp, (N, C, Ln), p, tag="n2")
        got, res, inp, out_ent = _run_bn1d(pth, x)
        ref = _ref_bn(x, *p, eps=1e-5)
        check("N=2 C=3 L=7 numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: N=3, C=16 (Cp==C aligned), L=1 ---------------------
        N, C, Ln = 3, 16, 1
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _bn_params(rng, C)
        pth = _make_bn1d_model(tmp, (N, C, Ln), p, tag="n3_aligned")
        got, res, inp, out_ent = _run_bn1d(pth, x)
        ref = _ref_bn(x, *p, eps=1e-5)
        check("N=3 C=16(L=1) Cp==C", int(inp["channel_pad"]) == 16, str(inp["channel_pad"]))
        check("N=3 C=16 L=1 numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: channel padding Cp>C (C=5 -> Cp=16), padding zero --
        N, C, Ln = 1, 5, 6
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _bn_params(rng, C)
        pth = _make_bn1d_model(tmp, (N, C, Ln), p, tag="cpad")
        got, res, inp, out_ent = _run_bn1d(pth, x)
        check("Cp>C padding", int(inp["channel_pad"]) == 16 and int(inp["channel_logical"]) == 5,
              "Cp=%s C=%s" % (inp["channel_pad"], inp["channel_logical"]))
        ref = _ref_bn(x, *p, eps=1e-5)
        check("Cp>C numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))
        # verify physical padding channels are zero in the output buffer
        g = import_onnx(pth, fold_constants=True, verify=True)
        res2 = L.lower_graph(g, precision="f16")
        out_ent2 = list(res2.io_layout["outputs"].values())[0]
        Cp = int(out_ent2["channel_pad"])
        phys = np.frombuffer(np.zeros(0, np.uint8), np.uint8)  # placeholder
        # re-interpret to inspect raw physical buffer
        ir = copy.deepcopy(res2.legacy_ir)
        inp2 = res2.io_layout["inputs"]["x"]
        phys_in = np.zeros((N, 1, Ln, Cp), np.float16)
        phys_in[:, 0, :, :C] = x.astype(np.float16).transpose(0, 2, 1)
        for it in ir["inputs"]:
            if it["name"] == inp2["buffer"]:
                it["init"] = "hex:" + phys_in.tobytes().hex()
        comp = GC.compile_graph(ir)
        env = GC.interpret(ir, comp)
        raw_phys = np.frombuffer(env[out_ent2["buffer"]], np.float16)[:N * 1 * Ln * Cp].reshape(N, 1, Ln, Cp)
        check("padding channels zero", bool(np.all(raw_phys[:, 0, :, C:] == 0)),
              "pad nonzero")

        # ---- positive: L variations (non-pow2, odd, longer) ---------------
        for Ln in (2, 5, 7, 33):
            N, C = 1, 4
            x = rng.standard_normal((N, C, Ln)).astype(np.float32)
            p = _bn_params(rng, C)
            pth = _make_bn1d_model(tmp, (N, C, Ln), p, tag="len%d" % Ln)
            got, res, inp, out_ent = _run_bn1d(pth, x)
            ref = _ref_bn(x, *p, eps=1e-5)
            check("L=%d numeric" % Ln, _max_err(got, ref.astype(np.float16)) < 2e-2,
                  "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: epsilon variations ---------------------------------
        for eps in (0.0, 1e-5, 0.1):
            N, C, Ln = 1, 4, 5
            x = rng.standard_normal((N, C, Ln)).astype(np.float32)
            p = _bn_params(rng, C)
            pth = _make_bn1d_model(tmp, (N, C, Ln), p, eps=eps, tag="eps%g" % eps)
            got, res, inp, out_ent = _run_bn1d(pth, x)
            ref = _ref_bn(x, *p, eps=eps)
            check("eps=%g numeric" % eps, _max_err(got, ref.astype(np.float16)) < 2e-2,
                  "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: negative / mixed / extreme values ------------------
        N, C, Ln = 1, 4, 5
        x = np.zeros((N, C, Ln), np.float32)
        x[0, 0] = [-1000.0, 1000.0, -0.001, 0.001, 65000.0]
        x[0, 1] = [0.5, -0.5, 1e-4, -1e-4, 30000.0]
        x[0, 2] = [-65000.0, 0.0, 123.0, -123.0, 0.25]
        x[0, 3] = [1e-6, -1e-6, 500.0, -500.0, 60000.0]
        p = _bn_params(rng, C)
        # make scale/bias include negatives
        p = (p[0] * np.array([1, -1, 1, -1], np.float32),
             p[1] * np.array([-1, 1, -1, 1], np.float32), p[2], p[3])
        pth = _make_bn1d_model(tmp, (N, C, Ln), p, tag="extreme")
        got, res, inp, out_ent = _run_bn1d(pth, x)
        ref = _ref_bn(x, *p, eps=1e-5)
        # extreme values may saturate f16; compare only finite reference elements
        ref16 = ref.astype(np.float16).astype(np.float32)
        gotf = got.astype(np.float32)
        finite = np.isfinite(ref16)
        err = float(np.abs(gotf[finite] - ref16[finite]).max()) if finite.any() else 0.0
        check("extreme/negative values", err < 2.0, "max_err=%g" % err)

        # ---- positive: identity BN (scale=1,bias=0,mean=0,var=1) ----------
        N, C, Ln = 2, 4, 5
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = (np.ones(C, np.float32), np.zeros(C, np.float32),
             np.zeros(C, np.float32), np.ones(C, np.float32))
        pth = _make_bn1d_model(tmp, (N, C, Ln), p, tag="identity")
        got, res, inp, out_ent = _run_bn1d(pth, x)
        check("identity BN ~ input", _max_err(got, x.astype(np.float16)) < 1e-3,
              "max_err=%g" % _max_err(got, x.astype(np.float16)))

        # ---- positive: chained BN -> BN (both standalone) -----------------
        N, C, Ln = 2, 4, 5
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p1 = _bn_params(rng, C)
        p2 = _bn_params(rng, C)
        nd1 = helper.make_node("BatchNormalization", ["x", "s1", "b1", "m1", "v1"], ["ya"], epsilon=1e-5)
        nd2 = helper.make_node("BatchNormalization", ["ya", "s2", "b2", "m2", "v2"], ["y"], epsilon=1e-5)
        pth = _save_model(os.path.join(tmp, "chain.onnx"), [nd1, nd2],
                          [("x", TensorProto.FLOAT, [N, C, Ln])],
                          [("y", TensorProto.FLOAT, [N, C, Ln])],
                          {"s1": p1[0], "b1": p1[1], "m1": p1[2], "v1": p1[3],
                           "s2": p2[0], "b2": p2[1], "m2": p2[2], "v2": p2[3]})
        g = import_onnx(pth, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        check("chained BN standalone (no fold)", res.stats.get("folded_bn", 0) == 0,
              "folded_bn=%s" % res.stats.get("folded_bn"))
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
        comp = GC.compile_graph(ir)
        env = GC.interpret(ir, comp)
        got = np.frombuffer(env[out_ent["buffer"]], np.float16)[:Nn * 1 * Lnn * Cp].reshape(Nn, 1, Lnn, Cp)
        got = got[:, 0, :, :Cn].transpose(0, 2, 1).reshape(Nn, Cn, Lnn)
        y1 = _ref_bn(x, *p1, eps=1e-5)
        y2 = _ref_bn(y1, *p2, eps=1e-5)
        check("chained BN numeric", _max_err(got, y2.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, y2.astype(np.float16)))

        # ---- positive: rank-4 BN numeric parity (bitwise physical) --------
        N, C, Ln = 2, 4, 5
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _bn_params(rng, C)
        # rank-3 NCL [N,C,L]
        pth3 = _make_bn1d_model(tmp, (N, C, Ln), p, tag="parity3")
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
        # rank-4 BN [N,C,1,L] same affine
        nd4 = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
        pth4 = _save_model(os.path.join(tmp, "parity4.onnx"), [nd4],
                           [("x", TensorProto.FLOAT, [N, C, 1, Ln])],
                           [("y", TensorProto.FLOAT, [N, C, 1, Ln])],
                           {"scale": p[0], "bias": p[1], "mean": p[2], "var": p[3]})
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

        # ---- positive: Conv1d -> BN (post-conv fold) ----------------------
        N, C, Ln = 2, 4, 6
        OC, K = 3, 3
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        w = (rng.standard_normal((OC, C, K)) * 0.4).astype(np.float32)
        b = (rng.standard_normal(OC) * 0.2).astype(np.float32)
        p = _bn_params(rng, OC)
        nd_c = helper.make_node("Conv", ["x", "w", "b"], ["yc"], kernel_shape=[K], strides=[1], pads=[1, 1])
        nd_bn = helper.make_node("BatchNormalization", ["yc", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
        pth = _save_model(os.path.join(tmp, "postconv.onnx"), [nd_c, nd_bn],
                          [("x", TensorProto.FLOAT, [N, C, Ln])],
                          [("y", TensorProto.FLOAT, [N, OC, Ln])],
                          {"w": w, "b": b, "scale": p[0], "bias": p[1], "mean": p[2], "var": p[3]})
        g = import_onnx(pth, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        check("post-conv BN folded", res.stats.get("folded_bn", 0) == 1,
              "folded_bn=%s" % res.stats.get("folded_bn"))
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
        # reference: conv then BN
        xp = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (1, 1)))
        yc = np.zeros((Nn, OC, Lnn), np.float32)
        for n in range(Nn):
            for oc in range(OC):
                for ic in range(C):
                    for k in range(K):
                        yc[n, oc] += xp[n, ic, k:k + Lnn] * w[oc, ic, k]
        yc += b.reshape(1, -1, 1)
        ref = _ref_bn(yc, *p, eps=1e-5)
        check("post-conv BN numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: BN -> Conv1d (standalone BN, conv consumes NCL) ----
        N, C, Ln = 2, 4, 6
        OC, K = 3, 3
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        w = (rng.standard_normal((OC, C, K)) * 0.4).astype(np.float32)
        b = (rng.standard_normal(OC) * 0.2).astype(np.float32)
        p = _bn_params(rng, C)
        nd_bn = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["yb"], epsilon=1e-5)
        nd_c = helper.make_node("Conv", ["yb", "w", "b"], ["y"], kernel_shape=[K], strides=[1], pads=[1, 1])
        pth = _save_model(os.path.join(tmp, "preconv.onnx"), [nd_bn, nd_c],
                          [("x", TensorProto.FLOAT, [N, C, Ln])],
                          [("y", TensorProto.FLOAT, [N, OC, Ln])],
                          {"w": w, "b": b, "scale": p[0], "bias": p[1], "mean": p[2], "var": p[3]})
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
        xb = _ref_bn(x, *p, eps=1e-5)
        xp = np.pad(xb.astype(np.float32), ((0, 0), (0, 0), (1, 1)))
        yc = np.zeros((Nn, OC, Lnn), np.float32)
        for n in range(Nn):
            for oc in range(OC):
                for ic in range(C):
                    for k in range(K):
                        yc[n, oc] += xp[n, ic, k:k + Lnn] * w[oc, ic, k]
        yc += b.reshape(1, -1, 1)
        check("BN->Conv1d numeric", _max_err(got, yc.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, yc.astype(np.float16)))

        # ---- positive: GAP rank-3 -> BN -----------------------------------
        N, C, Ln = 2, 4, 6
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _bn_params(rng, C)
        nd_gap = helper.make_node("GlobalAveragePool", ["x"], ["yg"])
        nd_bn = helper.make_node("BatchNormalization", ["yg", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
        pth = _save_model(os.path.join(tmp, "gapbn.onnx"), [nd_gap, nd_bn],
                          [("x", TensorProto.FLOAT, [N, C, Ln])],
                          [("y", TensorProto.FLOAT, [N, C, 1])],
                          {"scale": p[0], "bias": p[1], "mean": p[2], "var": p[3]})
        got, res, inp, out_ent = _run_bn1d(pth, x, in_name="x")
        # output is [N,C,1]
        yg = x.mean(axis=2, keepdims=True)
        ref = _ref_bn(yg, *p, eps=1e-5)
        check("GAP->BN io NCL", out_ent["logical_layout"] == "NCL" and out_ent["logical_shape"] == [N, C, 1],
              str(out_ent["logical_shape"]))
        check("GAP->BN numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: f16 graph-input dtype ------------------------------
        N, C, Ln = 1, 4, 5
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = tuple(a.astype(np.float16) for a in _bn_params(rng, C))
        pth = _make_bn1d_model(tmp, (N, C, Ln), p, tag="f16in", x_dtype=TensorProto.FLOAT16)
        got, res, inp, out_ent = _run_bn1d(pth, x)
        ref = _ref_bn(x, *[a.astype(np.float32) for a in p], eps=1e-5)
        check("f16 graph-input numeric", _max_err(got, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(got, ref.astype(np.float16)))

        # ---- positive: io_entry pack_input/unpack_output roundtrip --------
        N, C, Ln = 3, 5, 7
        x = rng.standard_normal((N, C, Ln)).astype(np.float32)
        p = _bn_params(rng, C)
        pth = _make_bn1d_model(tmp, (N, C, Ln), p, tag="packrt")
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
        ref = _ref_bn(x, *p, eps=1e-5)
        check("pack/unpack roundtrip numeric", _max_err(logical, ref.astype(np.float16)) < 2e-2,
              "max_err=%g" % _max_err(logical, ref.astype(np.float16)))

        # ---- negatives: fail-closed structured errors ---------------------
        C = 4
        base_inits = {"scale": np.ones(C, np.float32), "bias": np.zeros(C, np.float32),
                      "mean": np.zeros(C, np.float32), "var": np.ones(C, np.float32)}

        # training_mode=1 (importer; opset-13 schema lacks the attr, bypass checker)
        def _tm1():
            nd = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                  ["y"], epsilon=1e-5, training_mode=1)
            _save_model(os.path.join(tmp, "neg_tm1.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 5])], base_inits, validate=False)
            g = import_onnx(os.path.join(tmp, "neg_tm1.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg training_mode=1", _tm1, ("E_ATTR_VALUE",))

        # scale wrong length
        def _badlen():
            inits = dict(base_inits); inits["scale"] = np.ones(C + 1, np.float32)
            nd = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_badlen.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 5])], inits)
            g = import_onnx(os.path.join(tmp, "neg_badlen.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg scale wrong length", _badlen, ("E_SHAPE_INFER",))

        # scale dtype mismatch (input f32, scale f64)
        def _dtmismatch():
            inits = dict(base_inits); inits["scale"] = np.ones(C, np.float64)
            nd = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_dtmismatch.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 5])], inits)
            g = import_onnx(os.path.join(tmp, "neg_dtmismatch.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg scale dtype mismatch", _dtmismatch, ("E_DTYPE",))

        # wrong declared output shape
        def _badshape():
            nd = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_badshape.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 6])], base_inits)
            g = import_onnx(os.path.join(tmp, "neg_badshape.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg wrong output shape", _badshape, ("E_SHAPE_INFER",))

        # rank-5
        def _rank5():
            nd = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_r5.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 2, 3, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 2, 3, 5])], base_inits)
            g = import_onnx(os.path.join(tmp, "neg_r5.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg rank-5", _rank5, ("E_LOWERING", "E_SHAPE_INFER"))

        # rank-2
        def _rank2():
            nd = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_r2.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [2, C])],
                        [("y", TensorProto.FLOAT, [2, C])], base_inits)
            g = import_onnx(os.path.join(tmp, "neg_r2.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg rank-2", _rank2, ("E_LOWERING",))

        # f64 input dtype
        def _f64():
            inits = {"scale": np.ones(C, np.float64), "bias": np.zeros(C, np.float64),
                     "mean": np.zeros(C, np.float64), "var": np.ones(C, np.float64)}
            nd = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_f64.onnx"), [nd],
                        [("x", TensorProto.DOUBLE, [1, C, 5])],
                        [("y", TensorProto.DOUBLE, [1, C, 5])], inits)
            g = import_onnx(os.path.join(tmp, "neg_f64.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg f64 input", _f64, ("E_LOWERING",))

        # epsilon < 0
        def _negeps():
            nd = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["y"], epsilon=-1.0)
            _save_model(os.path.join(tmp, "neg_eps.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5])],
                        [("y", TensorProto.FLOAT, [1, C, 5])], base_inits)
            g = import_onnx(os.path.join(tmp, "neg_eps.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg epsilon<0", _negeps, ("E_ATTR_VALUE",))

        # non-const scale (graph input)
        def _nonconst():
            inits = {"bias": np.zeros(C, np.float32), "mean": np.zeros(C, np.float32),
                     "var": np.ones(C, np.float32)}
            nd = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_nonconst.onnx"), [nd],
                        [("x", TensorProto.FLOAT, [1, C, 5]), ("scale", TensorProto.FLOAT, [C])],
                        [("y", TensorProto.FLOAT, [1, C, 5])], inits)
            g = import_onnx(os.path.join(tmp, "neg_nonconst.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg non-const scale", _nonconst, ("E_LOWERING",))

        # dynamic shape
        def _dyn():
            nd = helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_dyn.onnx"), [nd],
                        [("x", TensorProto.FLOAT, ["N_dyn", "C_dyn", "L_dyn"])],
                        [("y", TensorProto.FLOAT, ["N_dyn", "C_dyn", "L_dyn"])], base_inits)
            g = import_onnx(os.path.join(tmp, "neg_dyn.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg dynamic shape", _dyn, ("E_DYNAMIC_SHAPE", "E_GRAPH"))

        # NLC rank-3 illegal layout (Add -> BN; importer treats dim1 as C)
        def _nlcbn():
            Nn, Lc, Cc = 2, 5, 4
            const = (rng.standard_normal((Nn, Lc, Cc)) * 0.1).astype(np.float32)
            inits = {"k": const, "scale": np.ones(Lc, np.float32), "bias": np.zeros(Lc, np.float32),
                     "mean": np.zeros(Lc, np.float32), "var": np.ones(Lc, np.float32)}
            nd_add = helper.make_node("Add", ["x", "k"], ["xa"])
            nd_bn = helper.make_node("BatchNormalization", ["xa", "scale", "bias", "mean", "var"], ["y"], epsilon=1e-5)
            _save_model(os.path.join(tmp, "neg_nlcbn.onnx"), [nd_add, nd_bn],
                        [("x", TensorProto.FLOAT, [Nn, Lc, Cc])],
                        [("y", TensorProto.FLOAT, [Nn, Lc, Cc])], inits)
            g = import_onnx(os.path.join(tmp, "neg_nlcbn.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg NLC rank-3 layout", _nlcbn, ("E_LOWERING",))

        print("\n%d passed, %d failed" % (PASS, FAIL))
        return 0 if FAIL == 0 else 1
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())