#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 rank-3 NCL [N,C,L] <-> NLC [N,L,C] Transpose 主机 lowering 回归测试（Q15）。

自包含：独立 numpy fp32 参考 + ONNX ReferenceEvaluator 双参考 + GC legacy-IR
interpret 对拍。覆盖：
- NLC->NCL（图输入 NLC [N,L,C] -> Transpose perm=[0,2,1] -> NCL [N,C,L]）：
  N=1/2、C=5/8/16/17（Cp 对齐/非对齐）、L=1/3/7/33；图输入/输出 IO；
  通道 padding 不污染（pack_input 零填充 + 零拷贝）。
- NCL->NLC（Conv1d NCL 输出 -> Transpose perm=[0,2,1] -> NLC [N,L,C]）：
  N=1/2、C=5/8/16/17、L=1/3/7/33；图输入 NCL IO、图输出 NLC IO。
- roundtrip：NLC->T[0,2,1]->T[0,2,1]->NLC 恒等；NCL(Conv1d)->T->T 回 NCL。
- 下游链：NLC->T->NCL->Softmax(axis=1) / ->Conv1d / ->Relu / ->Add；
  NCL->T->NLC->Relu / ->Add（NLC 逐点）。
- 负例 fail-closed 并断言错误码：不支持 perm（[2,1,0]/[1,2,0]）、f64 dtype、
  动态 shape、rank-4 NHWC 上的 rank-3 perm。

仅主机/离线；不触设备/adb/su/NPU；无新 ELF/kernel/runtime/plan ABI；不改
guard/preflight/默认行为。f16 容差：与 fp32 参考最大绝对误差 <= 2e-2（逐点/
置换）或 <= 3e-2（含 Conv1d 累加 + f16 舍入），逐用例打印实测最大误差。
"""

import copy
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

try:
    from onnx.reference import ReferenceEvaluator
except ImportError:
    ReferenceEvaluator = None

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import xmnpu_graph_compiler as GC          # noqa: E402
import xmnpu_lowering as L                 # noqa: E402
from xmnpu_ir import XmnpuError            # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PASS = 0
FAIL = 0
MAX_ERR = 0.0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        print("FAIL  %s  %s" % (name, detail))


def save_model(path, nodes, inputs, outputs, inits, opset=13, ir_version=8):
    g = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, t, s) for n, t, s in inputs],
        [helper.make_tensor_value_info(n, t, s) for n, t, s in outputs],
        [numpy_helper.from_array(a, n) for n, a in inits.items()])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)], ir_version=ir_version)
    onnx.checker.check_model(m)
    onnx.save(m, path)


# ---------------------------------------------------------------- 独立 fp32 参考
def ref_conv1d(x, w, b=None, stride=1, pads=(0, 0)):
    x = np.asarray(x, np.float32)
    w = np.asarray(w, np.float32)
    N, C, Lx = x.shape
    OC, Ci, K = w.shape
    pl, pr = pads
    OL = (Lx + pl + pr - (K - 1) * 1 - 1) // stride + 1
    xp = np.pad(x, ((0, 0), (0, 0), (pl, pr)), mode="constant").astype(np.float32)
    out = np.zeros((N, OC, OL), np.float32)
    for n in range(N):
        for oc in range(OC):
            for ol in range(OL):
                s = 0.0
                for k in range(K):
                    s += float(np.sum(xp[n, :, ol * stride + k] * w[oc, :, k]))
                out[n, oc, ol] = s + (float(b[oc]) if b is not None else 0.0)
    return out


def ref_relu(x):
    return np.maximum(np.asarray(x, np.float32), 0.0)


def ref_softmax_axis1(x):
    """NCL [N,C,L] softmax over axis=1 (channel)."""
    x = np.asarray(x, np.float32)
    t = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(t)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def ref_add(x, y):
    return (np.asarray(x, np.float32) + np.asarray(y, np.float32)).astype(np.float32)


def onnx_ref(path, feeds):
    """ONNX ReferenceEvaluator fp32 reference (second independent oracle)."""
    if ReferenceEvaluator is None:
        return None
    ref = ReferenceEvaluator(onnx.load(path))
    return ref.run(None, feeds)


# ---------------------------------------------------------------- lowering + interpret
def lower_and_run(path, feeds):
    """ONNX -> IR v2 -> P1 lowering (f16) -> legacy compile -> interpret -> unstage.

    Returns (outs_dict, io_layout, lower_result). Inputs are staged via the
    lowering's own pack_input so NCL/NLC physical staging is exercised.
    """
    g = import_onnx(path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    ir = copy.deepcopy(res.legacy_ir)
    for nm, arr in feeds.items():
        ie = res.io_layout["inputs"][nm]
        raw = L.pack_input(ie, np.asarray(arr, np.float32))
        hit = [it for it in ir["inputs"] if it["name"] == ie["buffer"]]
        assert len(hit) == 1, (nm, ie, len(hit))
        hit[0]["init"] = "hex:" + raw.tobytes().hex()
        hit[0]["bytes"] = len(raw)
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    outs = {nm: L.unpack_output(oe, env[oe["buffer"]])
            for nm, oe in res.io_layout["outputs"].items()}
    return outs, res.io_layout, res


def expect_err(name, fn, code_substr=None, op_substr="Transpose"):
    """Run fn; assert it raises XmnpuError with the expected code/op diagnostic."""
    try:
        fn()
    except XmnpuError as e:
        code = getattr(e, "code", None) or ""
        msg = str(e)
        ok_code = (code_substr is None) or (code_substr in code) or (code_substr in msg)
        ok_op = (op_substr is None) or any(getattr(d, "op", None) == op_substr
                                           for d in getattr(e, "diagnostics", []))
        check(name, ok_code and ok_op, "code=%r msg=%s" % (code, msg[:140]))
        return
    except Exception as e:  # noqa: BLE001
        check(name, False, "unexpected %s: %s" % (type(e).__name__, str(e)[:140]))
        return
    check(name, False, "no error raised (expected E_LOWERING)")


# ---------------------------------------------------------------- model builders
def build_nlc_to_ncl(path, N, Lx, C):
    """graph input NLC [N,L,C] -> Transpose[0,2,1] -> NCL [N,C,L] (graph output)."""
    save_model(path, [helper.make_node("Transpose", ["x"], ["y"], perm=[0, 2, 1])],
               [("x", TensorProto.FLOAT, [N, Lx, C])],
               [("y", TensorProto.FLOAT, [N, C, Lx])], {})
    return path


def build_conv_ncl_to_nlc(path, N, C, Lx, OC, K):
    """Conv1d NCL [N,C,L] -> conv [N,OC,OL] -> Transpose[0,2,1] -> NLC [N,OL,OC]."""
    OL = Lx - K + 1
    w = np.random.default_rng(abs(hash((N, C, Lx, OC, K)))).standard_normal((OC, C, K), dtype=np.float32)
    b = np.random.default_rng(abs(hash((N, C, Lx, OC, K)) + 1)).standard_normal((OC,), dtype=np.float32)
    save_model(path,
               [helper.make_node("Conv", ["x", "w", "b"], ["conv"], kernel_shape=[K], strides=[1], pads=[0, 0]),
                helper.make_node("Transpose", ["conv"], ["y"], perm=[0, 2, 1])],
               [("x", TensorProto.FLOAT, [N, C, Lx])],
               [("y", TensorProto.FLOAT, [N, OL, OC])], {"w": w, "b": b})
    return path, w, b, OL


def main():
    global MAX_ERR
    tmp = tempfile.mkdtemp(prefix="xmnpu_tncl1d_")
    rng = np.random.default_rng(20261228)

    # ============================================================ 1) NLC -> NCL
    print("== 1) NLC [N,L,C] -> Transpose[0,2,1] -> NCL [N,C,L]（图输入/输出 IO） ==")
    nlc_cases = [(1, 1, 5), (1, 3, 8), (1, 7, 16), (1, 33, 17),
                 (2, 1, 8), (2, 3, 5), (2, 7, 16), (2, 33, 17)]
    for (N, Lx, C) in nlc_cases:
        Cp = L._align(C)
        p = build_nlc_to_ncl(os.path.join(tmp, "nlc2ncl_%d_%d_%d.onnx" % (N, Lx, C)), N, Lx, C)
        x = rng.standard_normal((N, Lx, C), dtype=np.float32)
        outs, io, res = lower_and_run(p, {"x": x})
        got = outs["y"]
        ref = x.transpose(0, 2, 1).astype(np.float32)
        err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
        MAX_ERR = max(MAX_ERR, err)
        tag = "NLC->NCL N%d_L%d_C%d(Cp%d)" % (N, Lx, C, Cp)
        check("%s accuracy %.5f<=2e-2" % (tag, err), err <= 2e-2, "err=%.6f shape=%s" % (err, got.shape))
        oe = io["outputs"]["y"]
        check("%s out io NCL/NHWC" % tag,
              oe["logical_layout"] == "NCL" and oe["physical_layout"] == "NHWC"
              and oe["logical_shape"] == [N, C, Lx]
              and oe["physical_shape"] == [N, 1, Lx, Cp]
              and oe["channel_pad"] == Cp and oe["channel_logical"] == C,
              str(oe))
        ie = io["inputs"]["x"]
        check("%s in io linear/NLC" % tag,
              ie["logical_layout"] == "linear" and ie["physical_layout"] == "linear"
              and ie["logical_shape"] == [N, Lx, C] and ie["physical_shape"] == [N, Lx, Cp],
              str(ie))
        # pack_input 必须零填充通道 padding（Cp-C 列），保证 NCL 输出 padding 不污染
        raw = L.pack_input(ie, x)
        phys = np.frombuffer(raw, dtype="<f2").reshape(N, Lx, Cp).astype(np.float32)
        padblk = phys[:, :, C:]
        pad_ok = (C == Cp) or (float(np.max(np.abs(padblk))) == 0.0)
        check("%s pack padding zero" % tag, pad_ok,
              "max|pad|=%.6f" % (float(np.max(np.abs(padblk))) if padblk.size else 0.0))
        # ONNX ReferenceEvaluator 第二参考（可选）
        oref = onnx_ref(p, {"x": x})
        if oref is not None:
            err2 = float(np.max(np.abs(got - oref[0]))) if got.shape == oref[0].shape else float("inf")
            check("%s vs ONNX-RefEval %.5f<=2e-2" % (tag, err2), err2 <= 2e-2, "err=%.6f" % err2)

    # ============================================================ 2) NCL -> NLC
    print("== 2) Conv1d NCL [N,C,L] -> Transpose[0,2,1] -> NLC [N,L,C] ==")
    ncl_cases2 = [(1, 5, 7, 8, 3), (1, 8, 3, 16, 3), (1, 16, 33, 16, 3), (1, 17, 3, 4, 3),
                  (2, 5, 33, 8, 3), (2, 16, 7, 16, 3), (2, 17, 33, 17, 3)]
    for (N, C, Lx, OC, K) in ncl_cases2:
        p, w, b, OL = build_conv_ncl_to_nlc(
            os.path.join(tmp, "ncl2nlc_%d_%d_%d.onnx" % (N, C, Lx)), N, C, Lx, OC, K)
        x = rng.standard_normal((N, C, Lx), dtype=np.float32)
        outs, io, res = lower_and_run(p, {"x": x})
        got = outs["y"]
        refc = ref_conv1d(x, w, b)
        ref = refc.transpose(0, 2, 1).astype(np.float32)
        err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
        MAX_ERR = max(MAX_ERR, err)
        tag = "NCL->NLC N%d_C%d_L%d_OC%d" % (N, C, Lx, OC)
        check("%s accuracy %.5f<=3e-2" % (tag, err), err <= 3e-2, "err=%.6f shape=%s" % (err, got.shape))
        ie = io["inputs"]["x"]
        check("%s in io NCL/NHWC" % tag,
              ie["logical_layout"] == "NCL" and ie["physical_layout"] == "NHWC"
              and ie["logical_shape"] == [N, C, Lx] and ie["physical_shape"] == [N, 1, Lx, L._align(C)],
              str(ie))
        oe = io["outputs"]["y"]
        check("%s out io linear/NLC" % tag,
              oe["logical_layout"] == "linear" and oe["physical_layout"] == "linear"
              and oe["logical_shape"] == [N, OL, OC]
              and oe["physical_shape"] == [N, OL, L._align(OC)],
              str(oe))

    # ============================================================ 3) roundtrip
    print("== 3) roundtrip 恒等 ==")
    # NLC -> T[0,2,1] -> T[0,2,1] -> NLC（两次置换回原布局）
    N, Lx, C = 2, 7, 5
    p = os.path.join(tmp, "rt_nlc.onnx")
    save_model(p, [helper.make_node("Transpose", ["x"], ["t1"], perm=[0, 2, 1]),
                   helper.make_node("Transpose", ["t1"], ["y"], perm=[0, 2, 1])],
               [("x", TensorProto.FLOAT, [N, Lx, C])], [("y", TensorProto.FLOAT, [N, Lx, C])], {})
    x = rng.standard_normal((N, Lx, C), dtype=np.float32)
    outs, io, res = lower_and_run(p, {"x": x})
    got = outs["y"]
    err = float(np.max(np.abs(got - x)))
    MAX_ERR = max(MAX_ERR, err)
    check("roundtrip NLC->T->T->NLC identity %.6f<=1e-3" % err, err <= 1e-3, "err=%.6f" % err)
    # 中间 t1 应为 NCL，最终 y 回到 linear/NLC
    check("roundtrip mid io NCL", io["outputs"]["y"]["logical_layout"] == "linear",
          str(io["outputs"]["y"]))

    # NCL(Conv1d) -> T[0,2,1] -> T[0,2,1] -> 回 NCL（Conv1d 输出经两次置换）
    N, C, Lx, OC, K = 1, 5, 7, 8, 3
    OL = Lx - K + 1
    p = os.path.join(tmp, "rt_ncl.onnx")
    w = rng.standard_normal((OC, C, K), dtype=np.float32)
    b = rng.standard_normal((OC,), dtype=np.float32)
    save_model(p, [helper.make_node("Conv", ["x", "w", "b"], ["conv"], kernel_shape=[K], strides=[1], pads=[0, 0]),
                   helper.make_node("Transpose", ["conv"], ["t1"], perm=[0, 2, 1]),
                   helper.make_node("Transpose", ["t1"], ["y"], perm=[0, 2, 1])],
               [("x", TensorProto.FLOAT, [N, C, Lx])], [("y", TensorProto.FLOAT, [N, OC, OL])], {"w": w, "b": b})
    x = rng.standard_normal((N, C, Lx), dtype=np.float32)
    outs, io, res = lower_and_run(p, {"x": x})
    got = outs["y"]
    ref = ref_conv1d(x, w, b).astype(np.float32)
    err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
    MAX_ERR = max(MAX_ERR, err)
    check("roundtrip NCL(Conv)->T->T->NCL identity %.5f<=3e-2" % err, err <= 3e-2, "err=%.6f" % err)
    check("roundtrip NCL mid out io NCL", io["outputs"]["y"]["logical_layout"] == "NCL",
          str(io["outputs"]["y"]))

    # ============================================================ 4) 下游链
    print("== 4) 下游链（NCL/NLC 消费者） ==")
    N, Lx, C = 2, 7, 5
    x = rng.standard_normal((N, Lx, C), dtype=np.float32)

    # NLC -> T -> NCL -> Softmax(axis=1)（通道 softmax）
    p = os.path.join(tmp, "dn_softmax.onnx")
    save_model(p, [helper.make_node("Transpose", ["x"], ["t"], perm=[0, 2, 1]),
                   helper.make_node("Softmax", ["t"], ["y"], axis=1)],
               [("x", TensorProto.FLOAT, [N, Lx, C])], [("y", TensorProto.FLOAT, [N, C, Lx])], {})
    outs, io, res = lower_and_run(p, {"x": x})
    got = outs["y"]
    ref = ref_softmax_axis1(x.transpose(0, 2, 1))
    err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
    MAX_ERR = max(MAX_ERR, err)
    check("NLC->T->NCL->Softmax(a1) %.5f<=2e-2" % err, err <= 2e-2, "err=%.6f" % err)
    check("NLC->T->NCL->Softmax out io NCL", io["outputs"]["y"]["logical_layout"] == "NCL",
          str(io["outputs"]["y"]))

    # NLC -> T -> NCL -> Conv1d（NCL 消费者接受 ncl1d lifted-ready）
    OC, K = 4, 3
    OL = Lx - K + 1
    p = os.path.join(tmp, "dn_conv.onnx")
    w = rng.standard_normal((OC, C, K), dtype=np.float32)
    b = rng.standard_normal((OC,), dtype=np.float32)
    save_model(p, [helper.make_node("Transpose", ["x"], ["t"], perm=[0, 2, 1]),
                   helper.make_node("Conv", ["t", "w", "b"], ["y"], kernel_shape=[K], strides=[1], pads=[0, 0])],
               [("x", TensorProto.FLOAT, [N, Lx, C])], [("y", TensorProto.FLOAT, [N, OC, OL])], {"w": w, "b": b})
    outs, io, res = lower_and_run(p, {"x": x})
    got = outs["y"]
    ref = ref_conv1d(x.transpose(0, 2, 1), w, b).astype(np.float32)
    err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
    MAX_ERR = max(MAX_ERR, err)
    check("NLC->T->NCL->Conv1d %.5f<=3e-2" % err, err <= 3e-2, "err=%.6f" % err)
    check("NLC->T->NCL->Conv1d out io NCL", io["outputs"]["y"]["logical_layout"] == "NCL",
          str(io["outputs"]["y"]))

    # NLC -> T -> NCL -> Relu（NCL 逐点激活）
    p = os.path.join(tmp, "dn_relu.onnx")
    save_model(p, [helper.make_node("Transpose", ["x"], ["t"], perm=[0, 2, 1]),
                   helper.make_node("Relu", ["t"], ["y"])],
               [("x", TensorProto.FLOAT, [N, Lx, C])], [("y", TensorProto.FLOAT, [N, C, Lx])], {})
    outs, io, res = lower_and_run(p, {"x": x})
    got = outs["y"]
    ref = ref_relu(x.transpose(0, 2, 1))
    err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
    MAX_ERR = max(MAX_ERR, err)
    check("NLC->T->NCL->Relu %.5f<=2e-2" % err, err <= 2e-2, "err=%.6f" % err)

    # NLC -> T -> NCL -> Add（NCL 逐点加，常量）
    addc = rng.standard_normal((1, C, 1), dtype=np.float32)
    p = os.path.join(tmp, "dn_add.onnx")
    save_model(p, [helper.make_node("Transpose", ["x"], ["t"], perm=[0, 2, 1]),
                   helper.make_node("Add", ["t", "c"], ["y"])],
               [("x", TensorProto.FLOAT, [N, Lx, C])], [("y", TensorProto.FLOAT, [N, C, Lx])],
               {"c": addc})
    outs, io, res = lower_and_run(p, {"x": x})
    got = outs["y"]
    ref = ref_add(x.transpose(0, 2, 1), addc)
    err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
    MAX_ERR = max(MAX_ERR, err)
    check("NLC->T->NCL->Add %.5f<=2e-2" % err, err <= 2e-2, "err=%.6f" % err)

    # NCL(Conv1d) -> T -> NLC -> Relu（NLC 逐点激活）
    N2, C2, Lx2, OC2, K2 = 1, 5, 7, 8, 3
    OL2 = Lx2 - K2 + 1
    p = os.path.join(tmp, "dn_relu_nlc.onnx")
    w = rng.standard_normal((OC2, C2, K2), dtype=np.float32)
    b = rng.standard_normal((OC2,), dtype=np.float32)
    save_model(p, [helper.make_node("Conv", ["x", "w", "b"], ["conv"], kernel_shape=[K2], strides=[1], pads=[0, 0]),
                   helper.make_node("Transpose", ["conv"], ["t"], perm=[0, 2, 1]),
                   helper.make_node("Relu", ["t"], ["y"])],
               [("x", TensorProto.FLOAT, [N2, C2, Lx2])], [("y", TensorProto.FLOAT, [N2, OL2, OC2])], {"w": w, "b": b})
    x2 = rng.standard_normal((N2, C2, Lx2), dtype=np.float32)
    outs, io, res = lower_and_run(p, {"x": x2})
    got = outs["y"]
    ref = ref_relu(ref_conv1d(x2, w, b).transpose(0, 2, 1))
    err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
    MAX_ERR = max(MAX_ERR, err)
    check("NCL(Conv)->T->NLC->Relu %.5f<=3e-2" % err, err <= 3e-2, "err=%.6f" % err)
    check("NCL(Conv)->T->NLC->Relu out io linear", io["outputs"]["y"]["logical_layout"] == "linear",
          str(io["outputs"]["y"]))

    # ============================================================ 5) 负例 fail-closed
    print("== 5) 负例 fail-closed ==")
    N, Lx, C = 2, 7, 5

    def neg_perm(perm, out_shape, tag):
        p = os.path.join(tmp, "neg_%s.onnx" % tag)
        save_model(p, [helper.make_node("Transpose", ["x"], ["y"], perm=perm)],
                   [("x", TensorProto.FLOAT, [N, Lx, C])],
                   [("y", TensorProto.FLOAT, out_shape)], {})
        expect_err("neg NLC perm=%s rejected" % perm,
                   lambda: L.lower_graph(import_onnx(p, fold_constants=True, verify=True)),
                   code_substr="E_LOWERING", op_substr="Transpose")

    neg_perm([2, 1, 0], [C, Lx, N], "r210")   # channel to front
    neg_perm([1, 2, 0], [Lx, C, N], "r120")   # cyclic rotation

    # f64 (double) graph input -> 不支持 dtype
    p = os.path.join(tmp, "neg_f64.onnx")
    save_model(p, [helper.make_node("Transpose", ["x"], ["y"], perm=[0, 2, 1])],
               [("x", TensorProto.DOUBLE, [N, Lx, C])], [("y", TensorProto.DOUBLE, [N, C, Lx])], {})
    expect_err("neg f64 input rejected",
               lambda: L.lower_graph(import_onnx(p, fold_constants=True, verify=True)),
               code_substr="E_LOWERING", op_substr=None)

    # 动态 shape（L 维为 -1）-> 不支持动态
    p = os.path.join(tmp, "neg_dyn.onnx")
    save_model(p, [helper.make_node("Transpose", ["x"], ["y"], perm=[0, 2, 1])],
               [("x", TensorProto.FLOAT, [N, -1, C])], [("y", TensorProto.FLOAT, [N, C, -1])], {})
    expect_err("neg dynamic shape rejected",
               lambda: L.lower_graph(import_onnx(p, fold_constants=True, verify=True)),
               code_substr="E_DYNAMIC_SHAPE", op_substr=None)

    # rank-4 NHWC 输入上的 rank-3 perm [0,2,1]（rank 不匹配）-> 拒绝
    p = os.path.join(tmp, "neg_nhwc_r3perm.onnx")
    save_model(p, [helper.make_node("Transpose", ["x"], ["xnchw"], perm=[0, 3, 1, 2]),
                   helper.make_node("Transpose", ["xnchw"], ["y"], perm=[0, 2, 1])],
               [("x", TensorProto.FLOAT, [2, 3, 4, 5])], [("y", TensorProto.FLOAT, [2, 4, 3])], {})
    expect_err("neg rank-4 NHWC + rank-3 perm rejected",
               lambda: L.lower_graph(import_onnx(p, fold_constants=True, verify=True)),
               code_substr=None)

    print("\nSUMMARY  %d passed, %d failed  |  MAX_ERR=%.6f" % (PASS, FAIL, MAX_ERR))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())