#!/usr/bin/env python3
"""P1 rank-3 NCL (1-D) 逐点位置/批次广播主机 lowering 测试（Stage C）。

覆盖 rank-3 NCL [N,C,L] f16 逐点 Add/Sub/Mul 的常量位置/批次广播：
  [C,L]    逐通道位置偏置/尺度，沿 N 广播
  [1,C,L]  逐通道位置偏置，沿 N 广播
  [1,1,L]  逐位置偏置，沿 N/C 广播
  [N,C,1]  逐批逐通道偏置（N>1），沿 L 广播
物理布局 NHWC [N,1,L,Cp]（N*L 行 × Cp，每行 = C 个值 + (Cp-C) 零填充）。
上游链路：Conv1d / BatchNormalization1d / Relu / Pad / Concat / GlobalAveragePool1d；
回归：标量广播、[C,1]/[1,C,1] 通道偏置、双 ncl1d、GAP→Add[N,C,1] 同 shape。
负例验证 fail-closed（不支持形状、C/L 不匹配、rank、动态操作数、dtype、NLC/NCL 混用）。
用独立 numpy fp32 参考 + GC interpret 对拍（f16 容差 ATOL=2e-2，与
ncl1d_act/bn1d/bcast 测试同口径），并报告最大误差。

仅常量操作数支持位置/批次广播；动态操作数显式 fail-closed（见笔记
notes/xmnpu-p1-ncl1d-bcast-pos.md）。

运行：tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_bcast_pos.py
仅主机/离线；不触设备；不新增 kernel/ELF/runtime/plan ABI。
"""
import copy
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xmnpu_graph_compiler as GC
import xmnpu_lowering as LM
from xmnpu_onnx_importer import import_onnx
from xmnpu_ir import XmnpuError

# f16 累加容差（与 conv1d/bn1d/ncl1d_act/bcast 测试一致口径）
ATOL = 2e-2

_PASS = 0
_FAIL = 0
_MAX_ERR = 0.0


def _report(name, ok, detail=""):
    global _PASS, _FAIL, _MAX_ERR
    if ok:
        _PASS += 1
        print("  PASS  %-56s %s" % (name, detail))
    else:
        _FAIL += 1
        print("  FAIL  %-56s %s" % (name, detail))


def save_model(path, nodes, inputs, outputs, inits, opset=13):
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(a), name=nm) for nm, a in inits.items()])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def run(model_path, x, in_name="x"):
    """lower + interpret，返回逻辑 [N,C,L] fp32 输出。"""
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
    arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    No, Co, Lo = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = arr[:No * 1 * Lo * CpO].reshape(No, 1, Lo, CpO)
    return out_phys[:, 0, :, :Co].transpose(0, 2, 1).reshape(No, Co, Lo)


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
def ref_conv1d(x, w, b=None, stride=1, dilation=1, pads=(0, 0), group=1):
    x = np.asarray(x, np.float32)
    w = np.asarray(w, np.float32)
    N, C, Lx = x.shape
    OC, Cg, K = w.shape
    pl, pr = pads
    xpad = np.pad(x, ((0, 0), (0, 0), (pl, pr)))
    OL = (Lx + pl + pr - dilation * (K - 1) - 1) // stride + 1
    y = np.zeros((N, OC, OL), dtype=np.float32)
    for n in range(N):
        for oc in range(OC):
            for ic in range(Cg):
                for k in range(K):
                    start = k * dilation
                    y[n, oc] += xpad[n, ic, start:start + OL * stride:stride] * w[oc, ic, k]
    if b is not None:
        y += np.asarray(b, np.float32).reshape(1, -1, 1)
    return y


def ref_bn1d(x, scale, bias, mean, var, eps=1e-5):
    x = np.asarray(x, np.float32)
    scale = np.asarray(scale, np.float32).reshape(1, -1, 1)
    bias = np.asarray(bias, np.float32).reshape(1, -1, 1)
    mean = np.asarray(mean, np.float32).reshape(1, -1, 1)
    var = np.asarray(var, np.float32).reshape(1, -1, 1)
    return (x - mean) / np.sqrt(var + eps) * scale + bias


def ref_gap1d(x):
    x = np.asarray(x, np.float32)
    return x.mean(axis=2, keepdims=True)  # [N,C,1]


def _maxerr(got, ref):
    return float(np.abs(np.asarray(got, np.float32) - np.asarray(ref, np.float32)).max())


def _check(name, got, ref):
    global _MAX_ERR
    e = _maxerr(got, ref)
    _MAX_ERR = max(_MAX_ERR, e)
    _report(name, e < ATOL, "err=%.6f" % e)


# 形状描述符 -> bias 数组在 ONNX 模型中的形状
def _bias_shape(shape_kind, N, C, L):
    if shape_kind == "CL":        # [C,L] 沿 N 广播
        return (C, L)
    if shape_kind == "1CL":       # [1,C,L] 沿 N 广播
        return (1, C, L)
    if shape_kind == "11L":       # [1,1,L] 沿 N/C 广播
        return (1, 1, L)
    if shape_kind == "NC1":       # [N,C,1] 沿 L 广播
        return (N, C, 1)
    raise ValueError("unknown shape_kind %r" % (shape_kind,))


# ---------------------------------------------------------------- 正例
def positive_cases(tmp):
    rng = np.random.default_rng(2024)

    # (op, shape_kind, N, C, L)；Conv k=3,pad=1,stride=1 -> OL=L；C_in=C_out=C
    cases = [
        # [C,L] 逐通道位置偏置：Add/Sub/Mul × N=1/2 × C 对齐/非对齐 × L 奇偶
        ("Add", "CL", 1, 5, 7),     # 奇 L，C 非对齐 (Cp=16)
        ("Add", "CL", 2, 5, 6),     # 偶 L，N=2
        ("Sub", "CL", 1, 16, 7),    # Sub，C=16 对齐 (Cp=16 无填充)
        ("Sub", "CL", 2, 17, 6),    # Sub，C=17 非对齐 (Cp=32，15 填充)
        ("Mul", "CL", 1, 8, 11),    # Mul，奇 L，C=8
        ("Mul", "CL", 2, 5, 7),     # Mul，N=2
        # [1,C,L] 沿 N 广播
        ("Add", "1CL", 2, 5, 7),
        ("Sub", "1CL", 1, 8, 6),
        ("Mul", "1CL", 2, 16, 7),
        # [1,1,L] 沿 N/C 广播
        ("Add", "11L", 2, 5, 6),
        ("Sub", "11L", 1, 17, 7),
        ("Mul", "11L", 1, 8, 7),
        # [N,C,1] 逐批逐通道偏置（N>1）沿 L 广播
        ("Add", "NC1", 2, 5, 7),
        ("Sub", "NC1", 2, 8, 6),
        ("Mul", "NC1", 2, 16, 7),
        ("Add", "NC1", 2, 17, 11),  # C=17 非对齐，奇 L
    ]
    for idx, (op, kind, N, C, Lseq) in enumerate(cases):
        x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
        w = rng.standard_normal((C, C, 3)).astype(np.float32)
        bshape = _bias_shape(kind, N, C, Lseq)
        bias = rng.standard_normal(bshape).astype(np.float32)
        conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                                strides=[1], pads=[1, 1], group=1)
        elem = helper.make_node(op, ["conv", "bias"], ["y"])
        p = save_model(os.path.join(tmp, "pos_%s_%s_%d_%d_%d.onnx" % (op, kind, N, C, Lseq)),
                       [conv, elem], [("x", TensorProto.FLOAT, [N, C, Lseq])],
                       [("y", TensorProto.FLOAT, [N, C, Lseq])],
                       {"w": w, "bias": bias})
        got = run(p, x)
        base = ref_conv1d(x, w, None, stride=1, pads=(1, 1))
        bb = np.asarray(bias, np.float32)
        if kind == "CL":
            bb = bb[np.newaxis, :, :]  # [C,L] 沿 N 广播
        ref = {"Add": base + bb, "Sub": base - bb, "Mul": base * bb}[op]
        _check("%s bias%s N=%d C=%d L=%d" % (op, kind, N, C, Lseq), got, ref)

    # --- 常量在第一个操作数：Add(bias, conv) / Sub(bias, conv)（Sub 语义 = bias - x）---
    N, C, Lseq = 2, 5, 7
    x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
    w = rng.standard_normal((C, C, 3)).astype(np.float32)
    bias = rng.standard_normal((C, Lseq)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                            strides=[1], pads=[1, 1], group=1)
    base = ref_conv1d(x, w, None, stride=1, pads=(1, 1))
    bb = bias[np.newaxis, :, :]
    add_first = helper.make_node("Add", ["bias", "conv"], ["y"])
    p = save_model(os.path.join(tmp, "add_bias_first_CL.onnx"), [conv, add_first],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])], {"w": w, "bias": bias})
    _check("Add(bias[C,L], conv) 常量在前", run(p, x), base + bb)

    sub_first = helper.make_node("Sub", ["bias", "conv"], ["y"])
    p = save_model(os.path.join(tmp, "sub_bias_first_CL.onnx"), [conv, sub_first],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])], {"w": w, "bias": bias})
    _check("Sub(bias[C,L], conv) 常量在前", run(p, x), bb - base)

    # --- 链式：Add -> Relu ---
    bias = rng.standard_normal((C, Lseq)).astype(np.float32)
    add = helper.make_node("Add", ["conv", "bias"], ["convb"])
    relu = helper.make_node("Relu", ["convb"], ["y"])
    p = save_model(os.path.join(tmp, "add_relu_CL.onnx"), [conv, add, relu],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])], {"w": w, "bias": bias})
    _check("Conv1d->Add[C,L]->Relu", run(p, x), np.maximum(base + bias[np.newaxis], 0.0))

    # --- 链式：BN1d -> Add[C,L] ---
    scale = rng.standard_normal((C,)).astype(np.float32)
    bnb = rng.standard_normal((C,)).astype(np.float32)
    mean = rng.standard_normal((C,)).astype(np.float32)
    var = np.abs(rng.standard_normal((C,)).astype(np.float32)) + 0.5
    bn = helper.make_node("BatchNormalization", ["conv", "scale", "bnb", "mean", "var"], ["bn"])
    add2 = helper.make_node("Add", ["bn", "bias"], ["y"])
    p = save_model(os.path.join(tmp, "bn_add_CL.onnx"), [conv, bn, add2],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])],
                   {"w": w, "scale": scale, "bnb": bnb, "mean": mean, "var": var, "bias": bias})
    bnref = ref_bn1d(base, scale, bnb, mean, var)
    _check("Conv1d->BN1d->Add[C,L]", run(p, x), bnref + bias[np.newaxis])

    # --- 链式：Add[C,L] -> Pad（L 末端补 2 零）---
    pads = np.array([0, 0, 0, 0, 0, 2], dtype=np.int64)
    pad = helper.make_node("Pad", ["convb", "pads"], ["y"], mode="constant")
    p = save_model(os.path.join(tmp, "add_pad_CL.onnx"), [conv, add, pad],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq + 2])], {"w": w, "bias": bias, "pads": pads})
    padref = np.pad(base + bias[np.newaxis], ((0, 0), (0, 0), (0, 2)))
    _check("Conv1d->Add[C,L]->Pad", run(p, x), padref)

    # --- 链式：Add[C,L] -> Concat（与另一 Conv 输出拼接）---
    w2 = rng.standard_normal((C, C, 3)).astype(np.float32)
    conv2 = helper.make_node("Conv", ["x", "w2"], ["conv2"], kernel_shape=[3],
                             strides=[1], pads=[1, 1], group=1)
    cat = helper.make_node("Concat", ["convb", "conv2"], ["y"], axis=2)
    p = save_model(os.path.join(tmp, "add_cat_CL.onnx"), [conv, conv2, add, cat],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, 2 * Lseq])], {"w": w, "w2": w2, "bias": bias})
    base2 = ref_conv1d(x, w2, None, stride=1, pads=(1, 1))
    catref = np.concatenate([base + bias[np.newaxis], base2], axis=2)
    _check("Conv1d->Add[C,L]->Concat", run(p, x), catref)

    # --- GAP -> Add[N,C,1] 同 shape ncl1d 回归 ---
    gap = helper.make_node("GlobalAveragePool", ["conv"], ["gap"])
    gb = rng.standard_normal((N, C, 1)).astype(np.float32)
    addg = helper.make_node("Add", ["gap", "gb"], ["y"])
    p = save_model(os.path.join(tmp, "gap_add_NC1.onnx"), [conv, gap, addg],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, 1])], {"w": w, "gb": gb})
    gapref = ref_gap1d(base) + gb
    _check("GAP1d->Add[N,C,1] 同 shape 回归", run(p, x), gapref)

    # --- 回归：标量 / [C,1] / [1,C,1] / 双 ncl1d ---
    scalar = np.float32(0.5)
    adds = helper.make_node("Add", ["conv", "s"], ["y"])
    p = save_model(os.path.join(tmp, "reg_scalar.onnx"), [conv, adds],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])], {"w": w, "s": scalar})
    _check("回归 Add(conv, scalar)", run(p, x), base + scalar)

    c1 = rng.standard_normal((C,)).astype(np.float32)
    addc1 = helper.make_node("Add", ["conv", "bc1"], ["y"])
    p = save_model(os.path.join(tmp, "reg_C1.onnx"), [conv, addc1],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])], {"w": w, "bc1": c1.reshape(C, 1)})
    _check("回归 Add(conv, bias[C,1])", run(p, x), base + c1.reshape(1, -1, 1))

    c13 = rng.standard_normal((C,)).astype(np.float32)
    addc13 = helper.make_node("Add", ["conv", "bc13"], ["y"])
    p = save_model(os.path.join(tmp, "reg_1C1.onnx"), [conv, addc13],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])], {"w": w, "bc13": c13.reshape(1, C, 1)})
    _check("回归 Add(conv, bias[1,C,1])", run(p, x), base + c13.reshape(1, -1, 1))

    conv3 = helper.make_node("Conv", ["x", "w3"], ["conv3"], kernel_shape=[3],
                             strides=[1], pads=[1, 1], group=1)
    w3 = rng.standard_normal((C, C, 3)).astype(np.float32)
    addcc = helper.make_node("Add", ["conv", "conv3"], ["y"])
    p = save_model(os.path.join(tmp, "reg_cc.onnx"), [conv, conv3, addcc],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])], {"w": w, "w3": w3})
    _check("回归 Add(conv, conv) 双 ncl1d", run(p, x), base + ref_conv1d(x, w3, None, stride=1, pads=(1, 1)))


# ---------------------------------------------------------------- 负例 (fail-closed)
def negative_cases(tmp):
    rng = np.random.default_rng(99)
    N, C, Lseq, K = 2, 5, 7, 3
    x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
    w = rng.standard_normal((C, C, K)).astype(np.float32)
    pl = (K - 1) // 2

    def conv_add(bias_arr, tag, codes, x_in=None, out_shape=None, dyn=False):
        xi = x if x_in is None else x_in
        xin_shape = list(xi.shape) if xi.ndim == 3 else [xi.shape[0], xi.shape[1], xi.shape[2]]
        conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                                strides=[1], pads=[pl, pl], group=1)
        if dyn:
            add = helper.make_node("Add", ["conv", "bias"], ["y"])
            inputs = [("x", TensorProto.FLOAT, xin_shape),
                      ("bias", TensorProto.FLOAT, list(bias_arr.shape))]
        else:
            add = helper.make_node("Add", ["conv", "bias"], ["y"])
            inputs = [("x", TensorProto.FLOAT, xin_shape)]
        p = save_model(os.path.join(tmp, "neg_%s.onnx" % tag), [conv, add],
                       inputs, [("y", TensorProto.FLOAT, out_shape or [N, C, Lseq])],
                       {"w": w} if dyn else {"w": w, "bias": np.asarray(bias_arr)})
        return lambda: run(p, xi)

    # 不支持的常量广播形状 -> E_LOWERING（helper 结构化拒绝）
    expect_err("Add ncl1d + [1,L] (C==1 可广播) fail-closed",
               conv_add(rng.standard_normal((1, Lseq)).astype(np.float32), "1L",
                        {"E_LOWERING"}), {"E_LOWERING"})
    expect_err("Add ncl1d + rank-1 [C] fail-closed",
               conv_add(rng.standard_normal((C,)).astype(np.float32), "r1",
                        {"E_SHAPE_INFER", "E_LOWERING"}), {"E_SHAPE_INFER", "E_LOWERING"})
    expect_err("Add ncl1d + [N,1,1] (N>1) fail-closed",
               conv_add(rng.standard_normal((N, 1, 1)).astype(np.float32), "N11",
                        {"E_LOWERING"}), {"E_LOWERING"})
    expect_err("Add ncl1d + [C,L,1] rank-3 多余维 fail-closed",
               conv_add(rng.standard_normal((C, Lseq, 1)).astype(np.float32), "CL1",
                        {"E_LOWERING", "E_SHAPE_INFER"}), {"E_LOWERING", "E_SHAPE_INFER"})

    # C/L 不匹配（导入期形状推导即拒绝）
    expect_err("Add ncl1d + [C,L+1] L 不匹配 fail-closed",
               conv_add(rng.standard_normal((C, Lseq + 1)).astype(np.float32), "CLp",
                        {"E_SHAPE_INFER"}), {"E_SHAPE_INFER"})
    expect_err("Add ncl1d + [C+1,L] C 不匹配 fail-closed",
               conv_add(rng.standard_normal((C + 1, Lseq)).astype(np.float32), "CLCp",
                        {"E_SHAPE_INFER"}), {"E_SHAPE_INFER"})
    expect_err("Add ncl1d + [1,C,L,1] rank-4 fail-closed",
               conv_add(rng.standard_normal((1, C, Lseq, 1)).astype(np.float32), "r4",
                        {"E_SHAPE_INFER", "E_LOWERING"}), {"E_SHAPE_INFER", "E_LOWERING"})

    # 动态操作数（非 ncl1d ready）-> mixed-layout fail-closed
    expect_err("Add ncl1d + 动态 [N,C,1] fail-closed",
               conv_add(rng.standard_normal((N, C, 1)).astype(np.float32), "dynNC1",
                        {"E_LOWERING"}, dyn=True), {"E_LOWERING"})
    expect_err("Add ncl1d + 动态 [C,L] fail-closed",
               conv_add(rng.standard_normal((C, Lseq)).astype(np.float32), "dynCL",
                        {"E_LOWERING"}, dyn=True), {"E_LOWERING"})
    expect_err("Add ncl1d + 动态 [1,1,L] fail-closed",
               conv_add(rng.standard_normal((1, 1, Lseq)).astype(np.float32), "dyn11L",
                        {"E_LOWERING"}, dyn=True), {"E_LOWERING"})

    # dtype：f64 常量
    expect_err("Add ncl1d + f64 bias[C,L] fail-closed",
               conv_add(rng.standard_normal((C, Lseq)).astype(np.float64), "f64",
                        {"E_DTYPE", "E_LOWERING", "E_SHAPE_INFER"}),
               {"E_DTYPE", "E_LOWERING", "E_SHAPE_INFER"})

    # rank-5 输出
    x5 = rng.standard_normal((1, C, 1, 1, Lseq)).astype(np.float32)
    add5 = helper.make_node("Add", ["x", "s"], ["y"])
    p = save_model(os.path.join(tmp, "neg_rank5.onnx"), [add5],
                   [("x", TensorProto.FLOAT, [1, C, 1, 1, Lseq])],
                   [("y", TensorProto.FLOAT, [1, C, 1, 1, Lseq])],
                   {"s": np.float32(0.5)})
    expect_err("Add rank-5 fail-closed", lambda: run(p, x5),
                {"E_LOWERING", "E_SHAPE_INFER"})

    # NLC/NCL 混用：NLC rank-3 图输入 + ncl1d Conv 输出
    Nl, Lc, Oc = 1, 5, 5
    xnl = rng.standard_normal((Nl, Lc, Oc)).astype(np.float32)  # NLC [N,L,C]
    xc = rng.standard_normal((Nl, Oc, Lc)).astype(np.float32)   # Conv 输入 NCL
    wc = rng.standard_normal((Oc, Oc, K)).astype(np.float32)
    conv = helper.make_node("Conv", ["xc", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)
    addm = helper.make_node("Add", ["xnl", "conv"], ["y"])
    p = save_model(os.path.join(tmp, "neg_mixed.onnx"), [conv, addm],
                   [("xnl", TensorProto.FLOAT, [Nl, Lc, Oc]),
                    ("xc", TensorProto.FLOAT, [Nl, Oc, Lc])],
                   [("y", TensorProto.FLOAT, [Nl, Lc, Oc])], {"w": wc})
    expect_err("Add NLC 输入 + ncl1d Conv 输出 fail-closed",
               lambda: run(p, xnl, in_name="xnl"), {"E_LOWERING", "E_SHAPE_INFER"})


def main():
    tmp = tempfile.mkdtemp(prefix="test_ncl1d_bcast_pos_")
    try:
        print("== 正例：rank-3 NCL 位置/批次广播 [C,L]/[1,C,L]/[1,1,L]/[N,C,1] ==")
        positive_cases(tmp)
        print("== 负例：fail-closed ==")
        negative_cases(tmp)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n%d passed, %d failed; 正例最大误差 %.6f (f16 容差 ATOL=%g)"
          % (_PASS, _FAIL, _MAX_ERR, ATOL))
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())