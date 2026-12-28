#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Q14 — rank-4 NCHW f16 Pad：mode="edge" 与 constant_value!=0 扩展测试。

自包含：构造 ONNX 模型 → xmnpu importer → P1 lowering(f16) → 主机 interpret，
与 numpy f16 参考对拍。仅主机/离线，不触设备/adb/su/NPU，不 push。

覆盖：
  * edge 四边非对称 pad（N=1/2，C=5/8/16/17 对齐与非对齐，H/W 变化）
  * constant_value 非零（正/负/边界/非精确 f16），constant_value 输入与 legacy
    value 属性两条路径
  * 链式 Conv2D→Pad→Relu 与 Conv2D→Pad→Add
  * 既有 constant0 / reflect 回归（rank-4 行为不变）
  * 负例 fail-closed：N/C pad、负 pad、linear/reflect 不支持、rank5、动态 shape

说明（importer 限制，非本任务改动）：opset 13-17 的标准 constant_value 属性被
importer 的 check_attrs(("mode","pads","value")) 拒绝，故非零 constant 用
importer 支持的 constant_value 输入（input 2）或 legacy value 属性；这两者
opset13 的 onnx.checker 不接受，需跳过 checker（save_model use_checker=False）。

运行：tools/mlvenv/bin/python tools/test_xmnpu_onnx_pad_rank4_modes.py
"""
import os
import sys
import copy
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import onnx
from onnx import TensorProto, helper, numpy_helper

from xmnpu_onnx_importer import import_onnx
import xmnpu_lowering as L
import xmnpu_graph_compiler as GC

PASS = 0
FAIL = 0
MAXERR = 0.0
TOL_PAD = 1e-6      # 纯 pad（copy/fill）应逐位一致
TOL_CHAIN = 1e-2    # 链式含 Conv 累加，容许 f16 量化/累加误差


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        print("FAIL  %s  %s" % (name, detail))


def maxabs(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)))


def record(name, err, tol):
    global MAXERR
    MAXERR = max(MAXERR, err)
    check(name, err <= tol, "max_abs=%.6g (tol=%g)" % (err, tol))


def f16(x):
    return np.asarray(x, dtype=np.float16).astype(np.float32)


def save_model(tmp, name, nodes, inputs, outputs, inits, opset=13, use_checker=True):
    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info(nm, tp, shp) for nm, tp, shp in inputs],
        [helper.make_tensor_value_info(nm, tp, shp) for nm, tp, shp in outputs],
        [numpy_helper.from_array(np.asarray(a), name=nm) for nm, a in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    if use_checker:
        onnx.checker.check_model(m)
    p = os.path.join(tmp, name + ".onnx")
    onnx.save(m, p)
    return p


def run_lowered(mp, feeds, precision="f16"):
    g = import_onnx(mp, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision=precision)
    ir = copy.deepcopy(res.legacy_ir)
    for name, arr in feeds.items():
        ent = res.io_layout["inputs"][name]
        raw = L.pack_input(ent, np.asarray(arr)).tobytes()
        hit = [it for it in ir["inputs"] if it["name"] == ent["buffer"]]
        hit[0]["init"] = "hex:" + raw.hex()
        hit[0]["bytes"] = len(raw)
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    return res, {n: L.unpack_output(e, env[e["buffer"]])
                 for n, e in res.io_layout["outputs"].items()}


def onnx_pads_to_nppad(pads):
    """ONNX pads [nb,cb,hb,wb,ne,ce,he,we] -> np.pad [(nb,ne),(cb,ce),(hb,he),(wb,we)]。"""
    return [(pads[0], pads[4]), (pads[1], pads[5]),
            (pads[2], pads[6]), (pads[3], pads[7])]


def ref_pad(x, pads, mode, cv=0.0):
    """numpy f16 参考：rank-4 NCHW pad（仅空间 H/W，N/C pad=0）。"""
    xf = f16(x)
    npw = onnx_pads_to_nppad(pads)
    if mode == "constant":
        return np.pad(xf, npw, mode="constant", constant_values=np.float16(cv))
    return np.pad(xf, npw, mode=mode)


def conv2d_ref(x, w):
    """numpy f32 Conv2D 参考（stride=1, pad=0）：x[N,Cin,H,W], w[Cout,Cin,kh,kw]。"""
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    N, Cin, H, W = x.shape
    Cout, _, kh, kw = w.shape
    OH, OW = H - kh + 1, W - kw + 1
    out = np.zeros((N, Cout, OH, OW), dtype=np.float32)
    for n in range(N):
        for oc in range(Cout):
            for i in range(OH):
                for j in range(OW):
                    s = 0.0
                    for ic in range(Cin):
                        for a in range(kh):
                            for b in range(kw):
                                s += x[n, ic, i + a, j + b] * w[oc, ic, a, b]
                    out[n, oc, i, j] = s
    return out


def expect_import_fail(name, mp, substr):
    try:
        import_onnx(mp, fold_constants=True, verify=True)
        check(name, False, "expected import failure containing %r, got success" % substr)
    except Exception as e:
        msg = str(e)
        check(name, substr in msg, "expected %r in %r" % (substr, msg[:160]))


def expect_lower_fail(name, mp, substr):
    try:
        g = import_onnx(mp, fold_constants=True, verify=True)
    except Exception as e:
        check(name, False, "import failed unexpectedly: %s" % str(e)[:160])
        return
    pb = L.probe_lowering(g)
    err = pb.get("error", {})
    msg = err.get("message", "") if isinstance(err, dict) else str(err)
    check(name, pb["supported"] is False and substr in msg,
          "expected lower failure %r, got supported=%s msg=%r"
          % (substr, pb["supported"], msg[:160]))


def pad_only(tmp, name, x_shape, pads, mode, cv=0.0, cv_via="input",
             tol=TOL_PAD, seed=0):
    """构造单 Pad 节点模型并对拍。返回 (outs['y'], ref)。"""
    n, c, h, w = x_shape
    on = n + pads[0] + pads[4]
    oc = c + pads[1] + pads[5]
    oh = h + pads[2] + pads[6]
    ow = w + pads[3] + pads[7]
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(x_shape).astype(np.float32)
    inits = {"pads": np.array(pads, dtype=np.int64)}
    inputs = [("x", TensorProto.FLOAT, list(x_shape))]
    outputs = [("y", TensorProto.FLOAT, [on, oc, oh, ow])]
    use_checker = True
    if mode == "edge":
        nodes = [helper.make_node("Pad", ["x", "pads"], ["y"], mode="edge")]
    elif mode == "reflect":
        nodes = [helper.make_node("Pad", ["x", "pads"], ["y"], mode="reflect")]
    else:  # constant
        if cv == 0.0:
            nodes = [helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant")]
        else:
            use_checker = False
            if cv_via == "input":
                inits["cv"] = np.array(cv, dtype=np.float32)
                nodes = [helper.make_node("Pad", ["x", "pads", "cv"], ["y"],
                                          mode="constant")]
            else:  # legacy value 属性
                nodes = [helper.make_node("Pad", ["x", "pads"], ["y"],
                                          mode="constant", value=np.float32(cv))]
    mp = save_model(tmp, name, nodes, inputs, outputs, inits, use_checker=use_checker)
    res, outs = run_lowered(mp, {"x": x})
    check(name + "_shape", list(outs["y"].shape) == [on, oc, oh, ow],
          "got %s want %s" % (list(outs["y"].shape), [on, oc, oh, ow]))
    ref = ref_pad(x, pads, mode, cv)
    err = maxabs(outs["y"], ref)
    record(name, err, tol)
    return outs["y"], ref


def main():
    tmp = tempfile.mkdtemp(prefix="pad4modes_")

    # ---- edge：对称 / 四边非对称 / 对齐与非对齐 C / H/W 变化 ----
    pad_only(tmp, "edge_sym_n1_c8", (1, 8, 4, 4), [0, 0, 1, 1, 0, 0, 1, 1], "edge")
    pad_only(tmp, "edge_asym_n2_c5", (2, 5, 3, 5), [0, 0, 2, 1, 0, 0, 0, 2], "edge", seed=1)
    pad_only(tmp, "edge_c16_aligned", (1, 16, 5, 6), [0, 0, 1, 2, 0, 0, 2, 1], "edge", seed=2)
    pad_only(tmp, "edge_c17_unaligned", (1, 17, 4, 7), [0, 0, 0, 3, 0, 0, 1, 0], "edge", seed=3)
    pad_only(tmp, "edge_n2_c8_hw", (2, 8, 6, 3), [0, 0, 1, 1, 0, 0, 1, 1], "edge", seed=4)
    pad_only(tmp, "edge_only_top_left", (1, 8, 4, 4), [0, 0, 2, 1, 0, 0, 0, 0], "edge", seed=5)
    pad_only(tmp, "edge_only_bottom_right", (1, 8, 4, 4), [0, 0, 0, 0, 0, 0, 1, 3], "edge", seed=6)

    # ---- constant_value 非零：正/负/边界/非精确 f16；input 与 value attr ----
    pad_only(tmp, "cval_pos_1.5", (1, 8, 4, 4), [0, 0, 1, 1, 0, 0, 1, 1], "constant", cv=1.5)
    pad_only(tmp, "cval_neg_-2.5", (1, 8, 4, 4), [0, 0, 1, 1, 0, 0, 1, 1], "constant", cv=-2.5, seed=7)
    pad_only(tmp, "cval_small_0.5", (2, 5, 3, 5), [0, 0, 1, 0, 0, 0, 1, 2], "constant", cv=0.5, seed=8)
    pad_only(tmp, "cval_f16max_65504", (1, 8, 3, 4), [0, 0, 1, 1, 0, 0, 1, 1], "constant", cv=65504.0, seed=9)
    pad_only(tmp, "cval_f16min_-65504", (1, 8, 3, 4), [0, 0, 1, 1, 0, 0, 1, 1], "constant", cv=-65504.0, seed=10)
    pad_only(tmp, "cval_nonexact_0.1", (1, 8, 4, 4), [0, 0, 1, 1, 0, 0, 1, 1], "constant", cv=0.1, seed=11)
    pad_only(tmp, "cval_value_attr_2.5", (1, 8, 4, 4), [0, 0, 1, 1, 0, 0, 1, 1], "constant",
             cv=2.5, cv_via="value", seed=12)
    pad_only(tmp, "cval_asym_neg", (2, 16, 4, 4), [0, 0, 1, 2, 0, 0, 0, 1], "constant", cv=-3.25, seed=13)

    # ---- 既有 constant0 / reflect 回归（rank-4 行为不变）----
    pad_only(tmp, "const0_spatial", (1, 8, 4, 4), [0, 0, 1, 1, 0, 0, 1, 1], "constant", cv=0.0)
    pad_only(tmp, "const0_all_dims", (2, 8, 3, 5), [1, 1, 1, 1, 1, 1, 1, 1], "constant", cv=0.0, seed=14)
    pad_only(tmp, "reflect_spatial", (1, 8, 4, 4), [0, 0, 2, 1, 0, 0, 1, 2], "reflect", seed=15)

    # ---- 链式 Conv2D→Pad→Relu / Conv2D→Pad→Add ----
    chain_conv_pad_relu(tmp)
    chain_conv_pad_add(tmp)

    # ---- 负例 fail-closed ----
    neg_cases(tmp)

    print("")
    print("SUMMARY  %d passed, %d failed" % (PASS, FAIL))
    print("实测最大绝对误差（全部用例）: %.6g" % MAXERR)
    print("RESULT: %d passed, %d failed" % (PASS, FAIL))
    return 1 if FAIL else 0


def chain_conv_pad_relu(tmp):
    """Conv2D(3x3)→Pad(edge)→Relu，对拍 numpy 参考。"""
    rng = np.random.default_rng(21)
    x = (rng.standard_normal((1, 3, 5, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((4, 3, 3, 3)) * 0.3).astype(np.float32)
    inits = {"w": w, "pads": np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)}
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3, 3]),
        helper.make_node("Pad", ["conv", "pads"], ["pad"], mode="edge"),
        helper.make_node("Relu", ["pad"], ["y"]),
    ]
    inputs = [("x", TensorProto.FLOAT, [1, 3, 5, 5])]
    outputs = [("y", TensorProto.FLOAT, [1, 4, 5, 5])]  # conv 3x3 -> [1,4,3,3], pad+1 -> [1,4,5,5]
    mp = save_model(tmp, "chain_conv_pad_relu", nodes, inputs, outputs, inits)
    res, outs = run_lowered(mp, {"x": x})
    check("chain_conv_pad_relu_shape", list(outs["y"].shape) == [1, 4, 5, 5],
          "got %s" % (list(outs["y"].shape),))
    conv = conv2d_ref(f16(x), w)          # f16 输入，f32 累加参考
    ref = np.maximum(ref_pad(conv, [0, 0, 1, 1, 0, 0, 1, 1], "edge"), 0.0)
    err = maxabs(outs["y"], ref)
    record("chain_conv_pad_relu", err, TOL_CHAIN)


def chain_conv_pad_add(tmp):
    """Conv2D(3x3)→Pad(constant 非零)→Add(scalar bias)，对拍 numpy 参考。"""
    rng = np.random.default_rng(22)
    x = (rng.standard_normal((2, 3, 4, 6)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((4, 3, 3, 3)) * 0.3).astype(np.float32)
    bias = np.float32(-1.5)
    inits = {"w": w,
             "pads": np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64),
             "cv": np.array(2.5, dtype=np.float32),
             "bias": np.array(bias, dtype=np.float32)}
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3, 3]),
        helper.make_node("Pad", ["conv", "pads", "cv"], ["pad"], mode="constant"),
        helper.make_node("Add", ["pad", "bias"], ["y"]),
    ]
    inputs = [("x", TensorProto.FLOAT, [2, 3, 4, 6])]
    outputs = [("y", TensorProto.FLOAT, [2, 4, 4, 6])]  # conv 3x3 -> [2,4,2,4], pad+1 -> [2,4,4,6]
    mp = save_model(tmp, "chain_conv_pad_add", nodes, inputs, outputs, inits,
                    use_checker=False)  # cv 输入 opset13 checker 不接受
    res, outs = run_lowered(mp, {"x": x})
    check("chain_conv_pad_add_shape", list(outs["y"].shape) == [2, 4, 4, 6],
          "got %s" % (list(outs["y"].shape),))
    conv = conv2d_ref(f16(x), w)
    ref = ref_pad(conv, [0, 0, 1, 1, 0, 0, 1, 1], "constant", cv=2.5) + bias
    err = maxabs(outs["y"], ref)
    record("chain_conv_pad_add", err, TOL_CHAIN)


def neg_cases(tmp):
    # N/C pad + edge → fail-closed
    mp = save_model(tmp, "neg_edge_npad",
                    [helper.make_node("Pad", ["x", "pads"], ["y"], mode="edge")],
                    [("x", TensorProto.FLOAT, [1, 8, 4, 4])],
                    [("y", TensorProto.FLOAT, [2, 8, 6, 6])],
                    {"pads": np.array([1, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)})
    expect_lower_fail("neg_edge_npad", mp, "N/C pads must be 0")

    mp = save_model(tmp, "neg_edge_cpad",
                    [helper.make_node("Pad", ["x", "pads"], ["y"], mode="edge")],
                    [("x", TensorProto.FLOAT, [1, 8, 4, 4])],
                    [("y", TensorProto.FLOAT, [1, 9, 6, 6])],
                    {"pads": np.array([0, 1, 1, 1, 0, 0, 1, 1], dtype=np.int64)})
    expect_lower_fail("neg_edge_cpad", mp, "N/C pads must be 0")

    # N/C pad + 非零 constant → fail-closed
    mp = save_model(tmp, "neg_cval_npad",
                    [helper.make_node("Pad", ["x", "pads", "cv"], ["y"], mode="constant")],
                    [("x", TensorProto.FLOAT, [1, 8, 4, 4])],
                    [("y", TensorProto.FLOAT, [2, 8, 6, 6])],
                    {"pads": np.array([1, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64),
                     "cv": np.array(2.5, dtype=np.float32)}, use_checker=False)
    expect_lower_fail("neg_cval_npad", mp, "N/C pads must be 0")

    mp = save_model(tmp, "neg_cval_cpad",
                    [helper.make_node("Pad", ["x", "pads", "cv"], ["y"], mode="constant")],
                    [("x", TensorProto.FLOAT, [1, 8, 4, 4])],
                    [("y", TensorProto.FLOAT, [1, 9, 6, 6])],
                    {"pads": np.array([0, 1, 1, 1, 0, 0, 1, 1], dtype=np.int64),
                     "cv": np.array(2.5, dtype=np.float32)}, use_checker=False)
    expect_lower_fail("neg_cval_cpad", mp, "N/C pads must be 0")

    # 负 pad（裁剪）→ importer fail-closed
    mp = save_model(tmp, "neg_negpad",
                    [helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant")],
                    [("x", TensorProto.FLOAT, [1, 8, 4, 4])],
                    [("y", TensorProto.FLOAT, [1, 8, 3, 4])],
                    {"pads": np.array([0, 0, -1, 0, 0, 0, 0, 0], dtype=np.int64)})
    expect_import_fail("neg_negpad", mp, "negative pads")

    # mode=linear 不支持 → importer fail-closed
    mp = save_model(tmp, "neg_linear",
                    [helper.make_node("Pad", ["x", "pads"], ["y"], mode="linear")],
                    [("x", TensorProto.FLOAT, [1, 8, 4, 4])],
                    [("y", TensorProto.FLOAT, [1, 8, 6, 6])],
                    {"pads": np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)})
    expect_import_fail("neg_linear", mp, "mode")

    # reflect + N/C pad → fail-closed（既有 reflect 仅空间）
    mp = save_model(tmp, "neg_reflect_npad",
                    [helper.make_node("Pad", ["x", "pads"], ["y"], mode="reflect")],
                    [("x", TensorProto.FLOAT, [1, 8, 4, 4])],
                    [("y", TensorProto.FLOAT, [2, 8, 6, 6])],
                    {"pads": np.array([1, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)})
    expect_lower_fail("neg_reflect_npad", mp, "reflect")

    # rank5 → fail-closed（rank-5 需 2*5=10 个 pads）
    mp = save_model(tmp, "neg_rank5",
                    [helper.make_node("Pad", ["x", "pads"], ["y"], mode="edge")],
                    [("x", TensorProto.FLOAT, [1, 8, 4, 4, 4])],
                    [("y", TensorProto.FLOAT, [1, 8, 6, 4, 6])],
                    {"pads": np.array([0, 0, 1, 0, 1, 0, 0, 1, 0, 1], dtype=np.int64)})
    expect_lower_fail("neg_rank5", mp, "rank")

    # 动态 shape → fail-closed
    graph = helper.make_graph(
        [helper.make_node("Pad", ["x", "pads"], ["y"], mode="edge")],
        "neg_dyn",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, None, None])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, None, None])],
        [numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "pads")])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    mp = os.path.join(tmp, "neg_dyn.onnx")
    onnx.save(m, mp)
    expect_import_fail("neg_dyn", mp, "dynamic")


if __name__ == "__main__":
    sys.exit(main())