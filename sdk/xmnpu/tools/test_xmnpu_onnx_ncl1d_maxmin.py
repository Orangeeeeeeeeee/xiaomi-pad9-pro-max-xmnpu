#!/usr/bin/env python3
"""P1 rank-3 NCL (1-D) 逐点 Max/Min 主机 lowering 测试（Q16）。

覆盖 rank-3 NCL [N,C,L] f16 逐点 Max/Min（ONNX 两输入及以上，左折叠二元链）：
- 标量常量广播（含 L=1、C=1 退化）；
- 与输入同 shape 的动态 ncl1d operand（Conv1d/MaxPool1d/GAP1d/BN1d 输出）；
- 常量广播集（与 Add/Sub/Mul Stage B/C 同一 helper）：通道偏置 [C,1]/[1,C,1]、
  位置偏置 [C,L]/[1,C,L]/[1,1,L]、批次偏置 [N,C,1]（N>1）；
- variadic（3 输入）混合动态/常量左折叠；
- 常量在第一个操作数（Max(bias, conv) 等）；
- 链式：Conv1d→Max/Min→Relu/Add、BN1d→Max/Min、Conv1d→BN1d(fold)→Min、
  MaxPool1d→Max、GAP1d→Min（输出 [N,C,1]）；
- 图 IO：输出 logical_layout=NCL、physical [N,1,L,Cp] NHWC、channel_pad，
  与其他 ncl1d 算子同类；
- Cp padding 不污染结果（C=17→Cp=32 非常量广播常量时填充区全零）。

负例验证 fail-closed（动态广播、不支持的常量形状、C 不匹配、f64 常量/全 f64 图、
动态 shape、非法输入数、双动态 shape 不匹配、NLC/NCL 混用、rank-5）。

双参考：独立 numpy fp32 参考 + onnxruntime CPUExecutionProvider（ONNX gold standard，opset 13）。
注：onnx 1.24.0 的 onnx.reference.ReferenceEvaluator 对 BatchNormalization 有缺陷
（手算用例 + onnxruntime 交叉验证确认），故 ONNX 侧参考用 onnxruntime 而非 ReferenceEvaluator。
f16 容差 ATOL=2e-2（与 ncl1d bcast/conv1d 测试同口径），并报告最大误差。

结论性说明：rank-3 NCL Max/Min 由既有通用 `_lower_elementwise` 路径覆盖
（ELEMENTWISE 含 Max/Min；ncl1d_ctx 与 Stage B/C 广播 helper 与 op 无关），
本测试为覆盖验证，未改动 lowering 代码；rank-4/rank-2/NLC 既有 Max/Min 行为不变。

运行：tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_maxmin.py
仅主机/离线；不触设备；不新增 kernel/ELF/runtime/plan ABI。
"""
import copy
import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xmnpu_graph_compiler as GC
import xmnpu_lowering as LM
from xmnpu_onnx_importer import import_onnx
from xmnpu_ir import XmnpuError

# f16 容差（与 conv1d/bn1d/ncl1d bcast 测试一致口径）
ATOL = 2e-2

_PASS = 0
_FAIL = 0
_MAX_ERR_NP = 0.0
_MAX_ERR_ONNX = 0.0


def _report(name, ok, detail=""):
    global _PASS, _FAIL
    if ok:
        _PASS += 1
        print("  PASS  %-56s %s" % (name, detail))
    else:
        _FAIL += 1
        print("  FAIL  %-56s %s" % (name, detail))


def save_model(path, nodes, inputs, outputs, inits, opset=13, check=True):
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(a), name=nm) for nm, a in inits.items()])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    if check:
        onnx.checker.check_model(m)
    onnx.save(m, path)
    return path, m


def run(model_path, x, in_name="x"):
    """lower + interpret，返回 (逻辑 [N,C,L] fp32 输出, 输出 io entry, 物理 [N,1,L,Cp] f16)。"""
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = LM.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"][in_name]
    out_ent = list(res.io_layout["outputs"].values())[0]
    N, C, Lx = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((N, 1, Lx, Cp), dtype=np.float16)
    phys[:, 0, :, :C] = np.asarray(x, dtype=np.float16).transpose(0, 2, 1)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_ent["buffer"]]
    arr = np.frombuffer(ob, dtype=np.float16)
    No, Co, Lo = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = arr[:No * 1 * Lo * CpO].reshape(No, 1, Lo, CpO)
    logical = out_phys[:, 0, :, :Co].transpose(0, 2, 1).reshape(No, Co, Lo)
    return logical, out_ent, out_phys


def ref_onnx(model, feeds):
    """onnxruntime CPUExecutionProvider 独立参考（fp32，ONNX gold standard）。

    注：onnx 1.24.0 的 onnx.reference.ReferenceEvaluator 对 BatchNormalization 有缺陷
    （手算用例 x=[1,2,3], scale=2, bias=1, mean=0, var=1 期望 [3,5,7]，
    ReferenceEvaluator 给 [2.627,4.662,6.696]，onnxruntime 给 [3,5,7]），
    故 ONNX 侧参考用 onnxruntime。
    """
    sess = ort.InferenceSession(model.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    return sess.run(None, feeds)[0]


def expect_err(name, fn, codes):
    try:
        fn()
    except XmnpuError as ex:
        _report(name, ex.code in codes, "code=%s" % ex.code)
        return
    except Exception as ex:  # noqa: BLE001
        _report(name, False, "unexpected %s: %s" % (type(ex).__name__, ex))
        return
    _report(name, False, "no error raised (expected %s)" % (codes,))


# ---------------------------------------------------------------- 参考实现 (fp32)
def ref_conv1d(x, w, pads=(1, 1)):
    x = np.asarray(x, np.float32)
    w = np.asarray(w, np.float32)
    N, C, Lx = x.shape
    OC, Cg, K = w.shape
    pl, pr = pads
    xpad = np.pad(x, ((0, 0), (0, 0), (pl, pr)))
    OL = (Lx + pl + pr - K) + 1
    y = np.zeros((N, OC, OL), dtype=np.float32)
    for n in range(N):
        for oc in range(OC):
            for ic in range(Cg):
                for k in range(K):
                    y[n, oc] += xpad[n, ic, k:k + OL] * w[oc, ic, k]
    return y


def ref_maxpool1d(x, k, stride=1):
    x = np.asarray(x, np.float32)
    N, C, Lx = x.shape
    OL = (Lx - k) // stride + 1
    y = np.full((N, C, OL), -np.inf, dtype=np.float32)
    for n in range(N):
        for c in range(C):
            for i in range(OL):
                y[n, c, i] = x[n, c, i * stride:i * stride + k].max()
    return y


def ref_gap1d(x):
    x = np.asarray(x, np.float32)
    return x.mean(axis=2, keepdims=True)  # [N,C,1]


def ref_bn1d(x, scale, bias, mean, var, eps=1e-5):
    x = np.asarray(x, np.float32)
    scale = np.asarray(scale, np.float32).reshape(1, -1, 1)
    bias = np.asarray(bias, np.float32).reshape(1, -1, 1)
    mean = np.asarray(mean, np.float32).reshape(1, -1, 1)
    var = np.asarray(var, np.float32).reshape(1, -1, 1)
    return (x - mean) / np.sqrt(var + eps) * scale + bias


def _maxerr(got, ref):
    return float(np.abs(np.asarray(got, np.float32) - np.asarray(ref, np.float32)).max())


def _elem_ref(op, a, b):
    return np.maximum(a, b) if op == "Max" else np.minimum(a, b)


# ---------------------------------------------------------------- 正例
def positive_cases(tmp):
    global _MAX_ERR_NP, _MAX_ERR_ONNX
    rng = np.random.default_rng(2026)

    def check(name, got, ref_np, ref_on, extra_ok=True, extra_detail=""):
        global _MAX_ERR_NP, _MAX_ERR_ONNX
        e_np = _maxerr(got, ref_np)
        e_on = _maxerr(got, ref_on)
        _MAX_ERR_NP = max(_MAX_ERR_NP, e_np)
        _MAX_ERR_ONNX = max(_MAX_ERR_ONNX, e_on)
        ok = e_np < ATOL and e_on < ATOL and extra_ok
        _report(name, ok, "err_np=%.6f err_onnx=%.6f %s" % (e_np, e_on, extra_detail))

    # --- A) 标量常量广播：N=1/2 × C=5/8/16/17（对齐/非对齐）× L=1/3/7/33 ---
    scalar_grid = [(1, 5, 7), (2, 8, 6), (1, 16, 3), (2, 17, 33), (1, 8, 1), (2, 16, 7)]
    for op in ("Max", "Min"):
        for (N, C, L) in scalar_grid:
            x = rng.standard_normal((N, C, L)).astype(np.float32)
            w = rng.standard_normal((C, C, 3)).astype(np.float32)
            sv = float(rng.standard_normal())
            conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                                    strides=[1], pads=[1, 1], group=1)
            elem = helper.make_node(op, ["conv", "s"], ["y"])
            p, model = save_model(os.path.join(tmp, "scalar_%s_%d_%d_%d.onnx" % (op, N, C, L)),
                                  [conv, elem], [("x", TensorProto.FLOAT, [N, C, L])],
                                  [("y", TensorProto.FLOAT, [N, C, L])],
                                  {"w": w, "s": np.float32(sv)})
            got, _, _ = run(p, x)
            base = ref_conv1d(x, w)
            ref_np = _elem_ref(op, base, np.float32(sv))
            check("%s(conv, scalar) N=%d C=%d L=%d" % (op, N, C, L),
                  got, ref_np, ref_onnx(model, {"x": x}))

    # --- B) 常量广播形状集 × Max/Min ---
    bcast_combos = [(2, 5, 7), (1, 8, 3), (2, 17, 6)]
    for op in ("Max", "Min"):
        for (N, C, L) in bcast_combos:
            x = rng.standard_normal((N, C, L)).astype(np.float32)
            w = rng.standard_normal((C, C, 3)).astype(np.float32)
            conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                                    strides=[1], pads=[1, 1], group=1)
            base = ref_conv1d(x, w)
            for kind, shp in [("C1", (C, 1)), ("1C1", (1, C, 1)), ("CL", (C, L)),
                              ("1CL", (1, C, L)), ("11L", (1, 1, L)), ("NC1", (N, C, 1))]:
                arr = rng.standard_normal(shp).astype(np.float32)
                elem = helper.make_node(op, ["conv", "bias"], ["y"])
                p, model = save_model(
                    os.path.join(tmp, "bcast_%s_%s_%d_%d_%d.onnx" % (op, kind, N, C, L)),
                    [conv, elem], [("x", TensorProto.FLOAT, [N, C, L])],
                    [("y", TensorProto.FLOAT, [N, C, L])], {"w": w, "bias": arr})
                got, _, _ = run(p, x)
                if kind in ("C1", "1C1"):
                    bv = arr.reshape(1, C, 1)
                elif kind in ("CL", "1CL"):
                    bv = arr.reshape(1, C, L)
                elif kind == "11L":
                    bv = arr.reshape(1, 1, L)
                else:  # NC1（N=1 时退化为通道偏置，值相同）
                    bv = arr.reshape(N, C, 1)
                check("%s bias%s %r N=%d C=%d L=%d" % (op, kind, shp, N, C, L),
                      got, _elem_ref(op, base, bv), ref_onnx(model, {"x": x}))

    # --- C) 同 shape 动态 ncl1d operand（双 Conv1d）---
    for op in ("Max", "Min"):
        for (N, C, L) in [(2, 5, 7), (1, 17, 33)]:
            x = rng.standard_normal((N, C, L)).astype(np.float32)
            w1 = rng.standard_normal((C, C, 3)).astype(np.float32)
            w2 = rng.standard_normal((C, C, 3)).astype(np.float32)
            c1 = helper.make_node("Conv", ["x", "w1"], ["c1"], kernel_shape=[3],
                                  strides=[1], pads=[1, 1], group=1)
            c2 = helper.make_node("Conv", ["x", "w2"], ["c2"], kernel_shape=[3],
                                  strides=[1], pads=[1, 1], group=1)
            elem = helper.make_node(op, ["c1", "c2"], ["y"])
            p, model = save_model(os.path.join(tmp, "dual_%s_%d_%d_%d.onnx" % (op, N, C, L)),
                                  [c1, c2, elem], [("x", TensorProto.FLOAT, [N, C, L])],
                                  [("y", TensorProto.FLOAT, [N, C, L])],
                                  {"w1": w1, "w2": w2})
            got, _, _ = run(p, x)
            ref_np = _elem_ref(op, ref_conv1d(x, w1), ref_conv1d(x, w2))
            check("%s(conv, conv) 双 ncl1d N=%d C=%d L=%d" % (op, N, C, L),
                  got, ref_np, ref_onnx(model, {"x": x}))

    # --- D) variadic（3 输入）混合左折叠 ---
    N, C, L = 2, 5, 7
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w1 = rng.standard_normal((C, C, 3)).astype(np.float32)
    w2 = rng.standard_normal((C, C, 3)).astype(np.float32)
    c1 = helper.make_node("Conv", ["x", "w1"], ["c1"], kernel_shape=[3],
                          strides=[1], pads=[1, 1], group=1)
    c2 = helper.make_node("Conv", ["x", "w2"], ["c2"], kernel_shape=[3],
                          strides=[1], pads=[1, 1], group=1)
    b1 = ref_conv1d(x, w1)
    b2 = ref_conv1d(x, w2)
    sv = float(rng.standard_normal())
    mx = helper.make_node("Max", ["c1", "c2", "s"], ["y"])
    p, model = save_model(os.path.join(tmp, "var_max.onnx"), [c1, c2, mx],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, L])],
                          {"w1": w1, "w2": w2, "s": np.float32(sv)})
    got, _, _ = run(p, x)
    check("Max(c1,c2,scalar) variadic", got,
          np.maximum(np.maximum(b1, b2), np.float32(sv)), ref_onnx(model, {"x": x}))
    bl = rng.standard_normal((C, L)).astype(np.float32)
    mn = helper.make_node("Min", ["c1", "c2", "bias"], ["y"])
    p, model = save_model(os.path.join(tmp, "var_min.onnx"), [c1, c2, mn],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, L])],
                          {"w1": w1, "w2": w2, "bias": bl})
    got, _, _ = run(p, x)
    check("Min(c1,c2,bias[C,L]) variadic", got,
          np.minimum(np.minimum(b1, b2), bl.reshape(1, C, L)), ref_onnx(model, {"x": x}))
    bc = rng.standard_normal((1, C, 1)).astype(np.float32)
    mx2 = helper.make_node("Max", ["c1", "s", "bias"], ["y"])
    p, model = save_model(os.path.join(tmp, "var_max2.onnx"), [c1, c2, mx2],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, L])],
                          {"w1": w1, "w2": w2, "s": np.float32(sv), "bias": bc})
    got, _, _ = run(p, x)
    check("Max(c1,scalar,bias[1,C,1]) variadic", got,
          np.maximum(np.maximum(b1, np.float32(sv)), bc.reshape(1, C, 1)),
          ref_onnx(model, {"x": x}))

    # --- E) 常量在第一个操作数 ---
    N, C, L = 1, 5, 7
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((C, C, 3)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                            strides=[1], pads=[1, 1], group=1)
    base = ref_conv1d(x, w)
    bfirst = rng.standard_normal((C, 1)).astype(np.float32)
    mxf = helper.make_node("Max", ["bias", "conv"], ["y"])
    p, model = save_model(os.path.join(tmp, "const_first_max.onnx"), [conv, mxf],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, L])],
                          {"w": w, "bias": bfirst})
    got, _, _ = run(p, x)
    check("Max(bias[C,1], conv) 常量在前", got,
          _elem_ref("Max", bfirst.reshape(1, C, 1), base), ref_onnx(model, {"x": x}))
    bfirst2 = rng.standard_normal((1, C, 1)).astype(np.float32)
    mnf = helper.make_node("Min", ["bias", "conv"], ["y"])
    p, model = save_model(os.path.join(tmp, "const_first_min.onnx"), [conv, mnf],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, L])],
                          {"w": w, "bias": bfirst2})
    got, _, _ = run(p, x)
    check("Min(bias[1,C,1], conv) 常量在前", got,
          _elem_ref("Min", bfirst2.reshape(1, C, 1), base), ref_onnx(model, {"x": x}))

    # --- F) 链式 ---
    # F1: Conv1d -> Max -> Relu
    N, C, L = 2, 8, 6
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((C, C, 3)).astype(np.float32)
    bias = rng.standard_normal((C,)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                            strides=[1], pads=[1, 1], group=1)
    mx = helper.make_node("Max", ["conv", "bias"], ["mx"])
    relu = helper.make_node("Relu", ["mx"], ["y"])
    p, model = save_model(os.path.join(tmp, "chain_max_relu.onnx"), [conv, mx, relu],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, L])],
                          {"w": w, "bias": bias.reshape(C, 1)})
    got, _, _ = run(p, x)
    ref = np.maximum(np.maximum(ref_conv1d(x, w), bias.reshape(1, C, 1)), 0.0)
    check("Conv1d->Max->Relu N=%d C=%d L=%d" % (N, C, L), got, ref,
          ref_onnx(model, {"x": x}))
    # F2: Conv1d -> Min -> Add(scalar)
    N, C, L = 1, 5, 7
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((C, C, 3)).astype(np.float32)
    bias = rng.standard_normal((C,)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                            strides=[1], pads=[1, 1], group=1)
    mn = helper.make_node("Min", ["conv", "bias"], ["mn"])
    add = helper.make_node("Add", ["mn", "s"], ["y"])
    p, model = save_model(os.path.join(tmp, "chain_min_add.onnx"), [conv, mn, add],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, L])],
                          {"w": w, "bias": bias.reshape(1, C, 1), "s": np.float32(0.5)})
    got, _, _ = run(p, x)
    ref = np.minimum(ref_conv1d(x, w), bias.reshape(1, C, 1)) + 0.5
    check("Conv1d->Min->Add(scalar) N=%d C=%d L=%d" % (N, C, L), got, ref,
          ref_onnx(model, {"x": x}))
    # F3: BN1d(standalone) -> Max
    N, C, L = 2, 5, 7
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    scale = rng.standard_normal((C,)).astype(np.float32) + 1.0
    b = rng.standard_normal((C,)).astype(np.float32)
    mean = rng.standard_normal((C,)).astype(np.float32)
    var = np.abs(rng.standard_normal((C,)).astype(np.float32)) + 0.5
    thr = rng.standard_normal((C,)).astype(np.float32)
    bn = helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["bn"], epsilon=1e-5)
    mx = helper.make_node("Max", ["bn", "thr"], ["y"])
    p, model = save_model(os.path.join(tmp, "bn_max.onnx"), [bn, mx],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, L])],
                          {"s": scale, "b": b, "m": mean, "v": var,
                           "thr": thr.reshape(C, 1)})
    got, _, _ = run(p, x)
    ref = np.maximum(ref_bn1d(x, scale, b, mean, var), thr.reshape(1, C, 1))
    check("BN1d->Max N=%d C=%d L=%d" % (N, C, L), got, ref, ref_onnx(model, {"x": x}))
    # F4: Conv1d -> BN1d(fold) -> Min
    N, C, L = 1, 8, 3
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((C, C, 3)).astype(np.float32)
    scale = rng.standard_normal((C,)).astype(np.float32) + 1.0
    b = rng.standard_normal((C,)).astype(np.float32)
    mean = rng.standard_normal((C,)).astype(np.float32)
    var = np.abs(rng.standard_normal((C,)).astype(np.float32)) + 0.5
    thr = rng.standard_normal((C,)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                            strides=[1], pads=[1, 1], group=1)
    bn = helper.make_node("BatchNormalization", ["conv", "s", "b", "m", "v"], ["bn"], epsilon=1e-5)
    mn = helper.make_node("Min", ["bn", "thr"], ["y"])
    p, model = save_model(os.path.join(tmp, "conv_bn_min.onnx"), [conv, bn, mn],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, L])],
                          {"w": w, "s": scale, "b": b, "m": mean, "v": var,
                           "thr": thr.reshape(1, C, 1)})
    got, _, _ = run(p, x)
    ref = np.minimum(ref_bn1d(ref_conv1d(x, w), scale, b, mean, var), thr.reshape(1, C, 1))
    check("Conv1d->BN1d(fold)->Min N=%d C=%d L=%d" % (N, C, L), got, ref,
          ref_onnx(model, {"x": x}))
    # F5: MaxPool1d -> Max
    N, C, L, K, S = 2, 5, 7, 2, 2
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    bias = rng.standard_normal((C,)).astype(np.float32)
    OL = (L - K) // S + 1
    pool = helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[K], strides=[S])
    mx = helper.make_node("Max", ["p", "bias"], ["y"])
    p, model = save_model(os.path.join(tmp, "pool_max.onnx"), [pool, mx],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, OL])],
                          {"bias": bias.reshape(1, C, 1)})
    got, _, _ = run(p, x)
    check("MaxPool1d->Max N=%d C=%d" % (N, C), got,
          np.maximum(ref_maxpool1d(x, K, stride=S), bias.reshape(1, C, 1)),
          ref_onnx(model, {"x": x}))
    # F6: GAP1d -> Min（输出 [N,C,1]）
    N, C, L = 1, 5, 7
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    bias = rng.standard_normal((C,)).astype(np.float32)
    gap = helper.make_node("GlobalAveragePool", ["x"], ["g"])
    mn = helper.make_node("Min", ["g", "bias"], ["y"])
    p, model = save_model(os.path.join(tmp, "gap_min.onnx"), [gap, mn],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, 1])],
                          {"bias": bias.reshape(C, 1)})
    got, _, _ = run(p, x)
    check("GAP1d->Min N=%d C=%d (out [N,C,1])" % (N, C), got,
          np.minimum(ref_gap1d(x), bias.reshape(1, C, 1)), ref_onnx(model, {"x": x}))

    # --- G) 图 IO 布局（与其他 ncl1d 算子同类）---
    for op in ("Max", "Min"):
        N, C, L = 2, 17, 6
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        w = rng.standard_normal((C, C, 3)).astype(np.float32)
        conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                                strides=[1], pads=[1, 1], group=1)
        elem = helper.make_node(op, ["conv", "s"], ["y"])
        p, _ = save_model(os.path.join(tmp, "io_%s.onnx" % op), [conv, elem],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, L])],
                          {"w": w, "s": np.float32(0.25)})
        _, ioent, _ = run(p, x)
        Cp = LM._align(C)
        ok = (ioent["logical_layout"] == "NCL"
              and ioent["physical_layout"] == "NHWC"
              and ioent["logical_shape"] == [N, C, L]
              and ioent["physical_shape"] == [N, 1, L, Cp]
              and ioent["channel_pad"] == Cp
              and ioent["channel_logical"] == C
              and ioent["dtype"] == "f16")
        _report("IO %s 输出 NCL/NHWC [N,1,L,Cp] C=%d Cp=%d" % (op, C, Cp), ok,
                "logical=%r physical=%r" % (ioent["logical_layout"], ioent["physical_layout"]))

    # --- H) Cp padding 不污染（C=17→Cp=32，非常量广播常量填充区全零）---
    N, C, L = 1, 17, 6
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((C, C, 3)).astype(np.float32)
    bl = rng.standard_normal((C, L)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                            strides=[1], pads=[1, 1], group=1)
    for op in ("Max", "Min"):
        elem = helper.make_node(op, ["conv", "bias"], ["y"])
        p, _ = save_model(os.path.join(tmp, "pad_%s.onnx" % op), [conv, elem],
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, [N, C, L])],
                          {"w": w, "bias": bl})
        _, ioent, out_phys = run(p, x)
        pad = out_phys[:, 0, :, C:]
        _report("Cp padding 不污染 %s (C=17 Cp=%d 填充区全零)" % (op, ioent["channel_pad"]),
                bool(np.all(pad == 0)), "pad_absmax=%.1f" % float(np.abs(pad).max()))


# ---------------------------------------------------------------- 负例 (fail-closed)
def negative_cases(tmp):
    rng = np.random.default_rng(99)
    N, C, L, OC, K = 1, 5, 7, 6, 3
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((OC, C, K)).astype(np.float32)
    pl = (K - 1) // 2
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)

    def conv_elem(elem_node, tag, inits=None, x_in=None, out_shape=None,
                  check_model=True):
        xi = x if x_in is None else x_in
        xin_shape = list(xi.shape)
        p, _ = save_model(os.path.join(tmp, "neg_%s.onnx" % tag), [conv, elem_node],
                          [("x", TensorProto.FLOAT, xin_shape)],
                          [("y", TensorProto.FLOAT, out_shape or [N, OC, L])],
                          dict({"w": w}, **(inits or {})), check=check_model)
        return lambda: run(p, xi)

    # 非法输入数：Max 单输入（导入期 arity 检查）
    expect_err("Max 1 input fail-closed",
               conv_elem(helper.make_node("Max", ["conv"], ["y"]), "one_in"),
               {"E_GRAPH", "E_LOWERING", "E_IMPORT"})

    # 动态广播：rank-3 图输入 [1,C,1]（非 ncl1d）+ ncl1d Conv 输出
    y1 = rng.standard_normal((1, C, 1)).astype(np.float32)
    expect_err("Max 动态图输入[1,C,1] + ncl1d conv fail-closed",
               lambda: run(save_model(os.path.join(tmp, "neg_dynb.onnx"),
                           [conv, helper.make_node("Max", ["conv", "y"], ["z"])],
                           [("x", TensorProto.FLOAT, [N, C, L]),
                            ("y", TensorProto.FLOAT, [1, C, 1])],
                           [("z", TensorProto.FLOAT, [N, C, L])], {"w": w})[0], y1),
               {"E_LOWERING", "E_SHAPE_INFER"})

    # 动态广播：ncl1d GAP 输出 [N,C,1]（逻辑 shape 与输出 [N,C,L] 不匹配）
    gap = helper.make_node("GlobalAveragePool", ["x"], ["g"])
    expect_err("Max ncl1d conv + ncl1d GAP[N,C,1] 动态广播 fail-closed",
               lambda: run(save_model(os.path.join(tmp, "neg_gap.onnx"),
                           [conv, gap, helper.make_node("Max", ["conv", "g"], ["z"])],
                           [("x", TensorProto.FLOAT, [N, C, L])],
                           [("z", TensorProto.FLOAT, [N, C, L])], {"w": w})[0], x),
               {"E_SHAPE_INFER", "E_LOWERING"})

    # 不支持的常量形状：[1,L]（L==L 可广播但 helper 不支持）
    expect_err("Max const [1,L] fail-closed",
               conv_elem(helper.make_node("Max", ["conv", "bias"], ["y"]), "c1l",
                         {"bias": rng.standard_normal((1, L)).astype(np.float32)}),
               {"E_LOWERING", "E_SHAPE_INFER"})
    # Q18 (LayerNorm NCL1d) 使 rank-1 [L] 成为受支持的位置偏置广播；当 out C!=L 时
    # 长度==L 的 rank-1 按 [L] 接受（不再视为歧义 C）。这里验证该新行为。
    try:
        x_rl = rng.standard_normal((N, C, C)).astype(np.float32)
        got_rl, _, _ = run(save_model(os.path.join(tmp, "ok_r1L_max.onnx"),
                           [conv, helper.make_node("Max", ["conv", "bias"], ["y"])],
                           [("x", TensorProto.FLOAT, [N, C, C])],
                           [("y", TensorProto.FLOAT, [N, OC, C])],
                           {"w": w, "bias": rng.standard_normal((C,)).astype(np.float32)})[0], x_rl)
        _report("Max const rank-1 [L] position bias accepted (Q18)", got_rl.shape == (N, OC, C),
                "shape=%s" % (got_rl.shape,))
    except Exception as ex:
        _report("Max const rank-1 [L] position bias accepted (Q18)", False,
                "%s: %s" % (type(ex).__name__, ex))
    # [N,1,1]（N>1）
    expect_err("Max const [N,1,1] (N>1) fail-closed",
               conv_elem(helper.make_node("Max", ["conv", "bias"], ["y"]), "n11",
                         {"bias": rng.standard_normal((2, 1, 1)).astype(np.float32)},
                         x_in=rng.standard_normal((2, C, L)).astype(np.float32),
                         out_shape=[2, OC, L]),
               {"E_LOWERING", "E_SHAPE_INFER"})
    # C 不匹配（导入期形状推导拒绝）
    expect_err("Max const [3,1] C 不匹配 fail-closed",
               conv_elem(helper.make_node("Max", ["conv", "bias"], ["y"]), "cm1",
                         {"bias": rng.standard_normal((3, 1)).astype(np.float32)}),
               {"E_SHAPE_INFER", "E_LOWERING"})
    # f64 常量与 f32 动态混用
    expect_err("Max f64 const + f32 dyn fail-closed",
               conv_elem(helper.make_node("Max", ["conv", "bias"], ["y"]), "f64",
                         {"bias": rng.standard_normal((OC, 1)).astype(np.float64)}),
               {"E_DTYPE", "E_LOWERING", "E_SHAPE_INFER"})
    # 全 f64 图（导入通过，lowering fail-closed）
    g64 = helper.make_graph([helper.make_node("Max", ["x", "y"], ["z"])], "g64",
                            [helper.make_tensor_value_info("x", TensorProto.DOUBLE, [1, 3, 4]),
                             helper.make_tensor_value_info("y", TensorProto.DOUBLE, [1, 3, 4])],
                            [helper.make_tensor_value_info("z", TensorProto.DOUBLE, [1, 3, 4])], [])
    m64 = helper.make_model(g64, opset_imports=[helper.make_opsetid("", 13)])
    m64.ir_version = 8
    p64 = os.path.join(tmp, "neg_f64graph.onnx")
    onnx.save(m64, p64)
    expect_err("Max 全 f64 图 lowering fail-closed",
               lambda: run(p64, np.zeros((1, 3, 4), np.float64)),
               {"E_LOWERING", "E_DTYPE"})
    # 动态 shape（符号维度）
    gdyn = helper.make_graph([helper.make_node("Max", ["x", "y"], ["z"])], "gdyn",
                             [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", "C", "L"]),
                              helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", "C", "L"])],
                             [helper.make_tensor_value_info("z", TensorProto.FLOAT, ["N", "C", "L"])], [])
    mdyn = helper.make_model(gdyn, opset_imports=[helper.make_opsetid("", 13)])
    mdyn.ir_version = 8
    pdyn = os.path.join(tmp, "neg_dynshape.onnx")
    onnx.save(mdyn, pdyn)
    expect_err("Max 动态 shape fail-closed",
               lambda: run(pdyn, np.zeros((1, 3, 4), np.float32)),
               {"E_DYNAMIC_SHAPE", "E_SHAPE_INFER", "E_IMPORT", "E_GRAPH", "E_LOWERING"})
    # 双动态 ncl1d shape 不匹配（OC=5 vs OC=6，导入期广播失败）
    w_a = rng.standard_normal((5, C, K)).astype(np.float32)
    w_b = rng.standard_normal((6, C, K)).astype(np.float32)
    ca = helper.make_node("Conv", ["x", "wa"], ["ca"], kernel_shape=[K],
                          strides=[1], pads=[pl, pl], group=1)
    cb = helper.make_node("Conv", ["x", "wb"], ["cb"], kernel_shape=[K],
                          strides=[1], pads=[pl, pl], group=1)
    expect_err("Max 双 ncl1d shape 不匹配 fail-closed",
               lambda: run(save_model(os.path.join(tmp, "neg_mismatch.onnx"),
                           [ca, cb, helper.make_node("Max", ["ca", "cb"], ["z"])],
                           [("x", TensorProto.FLOAT, [N, C, L])],
                           [("z", TensorProto.FLOAT, [N, C, L])],
                           {"wa": w_a, "wb": w_b})[0], x),
               {"E_SHAPE_INFER", "E_LOWERING"})
    # NLC/NCL 混用：rank-3 图输入（NLC）+ ncl1d Conv 输出（令 L==OC 使形状可广播）
    Nl, Lc, Oc = 1, 5, 5
    xnl = rng.standard_normal((Nl, Lc, Oc)).astype(np.float32)
    xc = rng.standard_normal((Nl, Oc, Lc)).astype(np.float32)
    wc = rng.standard_normal((Oc, Oc, K)).astype(np.float32)
    convm = helper.make_node("Conv", ["xc", "wc"], ["conv"], kernel_shape=[K],
                             strides=[1], pads=[pl, pl], group=1)
    expect_err("Max NLC 输入 + ncl1d Conv 输出 fail-closed",
               lambda: run(save_model(os.path.join(tmp, "neg_mixed.onnx"),
                           [convm, helper.make_node("Max", ["xnl", "conv"], ["y"])],
                           [("xnl", TensorProto.FLOAT, [Nl, Lc, Oc]),
                            ("xc", TensorProto.FLOAT, [Nl, Oc, Lc])],
                           [("y", TensorProto.FLOAT, [Nl, Lc, Oc])], {"wc": wc})[0],
               xnl, in_name="xnl"),
               {"E_LOWERING", "E_SHAPE_INFER"})
    # rank-5 输出
    x5 = rng.standard_normal((1, C, 1, 1, L)).astype(np.float32)
    expect_err("Max rank-5 fail-closed",
               lambda: run(save_model(os.path.join(tmp, "neg_rank5.onnx"),
                           [helper.make_node("Max", ["x", "s"], ["y"])],
                           [("x", TensorProto.FLOAT, [1, C, 1, 1, L])],
                           [("y", TensorProto.FLOAT, [1, C, 1, 1, L])],
                           {"s": np.float32(0.5)})[0], x5),
               {"E_LOWERING", "E_SHAPE_INFER"})


def main():
    tmp = tempfile.mkdtemp(prefix="test_ncl1d_maxmin_")
    try:
        print("== 正例：rank-3 NCL 逐点 Max/Min（标量/同 shape/常量广播/链式/IO/padding）==")
        positive_cases(tmp)
        print("== 负例：fail-closed ==")
        negative_cases(tmp)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n%d passed, %d failed; 正例最大误差 numpy=%.6f onnx=%.6f (f16 容差 ATOL=%.0e)"
          % (_PASS, _FAIL, _MAX_ERR_NP, _MAX_ERR_ONNX, ATOL))
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())