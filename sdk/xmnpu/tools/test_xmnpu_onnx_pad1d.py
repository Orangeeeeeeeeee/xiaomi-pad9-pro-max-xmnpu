#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 rank-3 NCL [N,C,L] f16 Pad 主机 lowering 回归测试。

自包含：独立 numpy fp32 参考 + GC legacy-IR interpret 对拍。覆盖
- Conv1d→Pad（NCL 输入 lifted 到 ncl1d NHWC [N,1,L,Cp]）各种 pad 几何：
  N=1/2、C 对齐(16)/非对齐(3)、L 偶/奇、L 双侧非对称、N pad、C pad（含 Cp 重对齐）、
  constant 0；
- 下游链 Conv1d→Pad→Conv1d / →Relu / →MaxPool1d / →AveragePool1d / →BatchNormalization；
- reflect 仅 L 轴正例；
- 负例 fail-closed 并断言错误码：edge 带 N/C pad、constant_value!=0 带 N/C pad、
  负 pads、rank-5、f64 dtype（edge 与 constant_value!=0 的 L 轴正例见
  test_xmnpu_onnx_pad1d_modes.py）。

仅主机/离线；不触设备/adb/su/NPU；无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight。
f16 容差：与 fp32 参考最大绝对误差 <= 2e-2（conv 累加 + f16 舍入），逐用例打印实测最大误差。
"""

import copy
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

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


def save_model(path, nodes, inputs, outputs, inits, opset=13):
    g = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, t, s) for n, t, s in inputs],
        [helper.make_tensor_value_info(n, t, s) for n, t, s in outputs],
        [numpy_helper.from_array(a, n) for n, a in inits.items()])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)
    onnx.checker.check_model(m)
    onnx.save(m, path)


# ---------------------------------------------------------------- 独立 fp32 参考
def ref_conv1d(x, w, b=None, stride=1, pads=(0, 0), group=1):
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


def ref_pad(x, pads, mode="constant"):
    """NCL [N,C,L] pad，pads=[n0,c0,l0,n1,c1,l1]（NCL 顺序）。"""
    n0, c0, l0, n1, c1, l1 = pads
    x = np.asarray(x, np.float32)
    return np.pad(x, ((n0, n1), (c0, c1), (l0, l1)), mode=mode).astype(np.float32)


def ref_relu(x):
    return np.maximum(np.asarray(x, np.float32), 0.0)


def ref_maxpool1d(x, k, stride=None, pads=(0, 0)):
    x = np.asarray(x, np.float32)
    N, C, L = x.shape
    stride = k if stride is None else stride
    pl, pr = pads
    OL = (L + pl + pr - k) // stride + 1
    xp = np.pad(x, ((0, 0), (0, 0), (pl, pr)), mode="constant").astype(np.float32)
    out = np.zeros((N, C, OL), np.float32)
    for n in range(N):
        for c in range(C):
            for ol in range(OL):
                win = xp[n, c, ol * stride: ol * stride + k]
                out[n, c, ol] = float(np.max(win))
    return out


def ref_avgpool1d(x, k, stride=None, pads=(0, 0)):
    x = np.asarray(x, np.float32)
    N, C, L = x.shape
    stride = k if stride is None else stride
    pl, pr = pads
    OL = (L + pl + pr - k) // stride + 1
    xp = np.pad(x, ((0, 0), (0, 0), (pl, pr)), mode="constant").astype(np.float32)
    out = np.zeros((N, C, OL), np.float32)
    for n in range(N):
        for c in range(C):
            for ol in range(OL):
                win = xp[n, c, ol * stride: ol * stride + k]
                out[n, c, ol] = float(np.sum(win)) / float(k)
    return out


def ref_bn1d(x, scale, bias, mean, var, eps=1e-5):
    x = np.asarray(x, np.float32)
    N, C, L = x.shape
    scale = np.asarray(scale, np.float32).reshape(1, C, 1)
    bias = np.asarray(bias, np.float32).reshape(1, C, 1)
    mean = np.asarray(mean, np.float32).reshape(1, C, 1)
    var = np.asarray(var, np.float32).reshape(1, C, 1)
    return ((x - mean) / np.sqrt(var + eps) * scale + bias).astype(np.float32)


# ---------------------------------------------------------------- lowering + interpret
def lower_and_run(tmp, model_path, x, in_name="x"):
    """Lower a real ONNX graph (f16), stage NCL input, interpret, unstage output.

    Returns (got_ncl_f32, out_io_entry, lower_result). The graph input ``x`` is
    [N,C,L] NCL and must be consumed by a Conv1d so it lifts onto the ncl1d
    physical NHWC buffer [N,1,L,Cp].
    """
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"][in_name]
    out_ent = list(res.io_layout["outputs"].values())[0]
    N, C, Lx = inp["logical_shape"]
    Cp = int(inp["channel_pad"])
    x = np.asarray(x, np.float32)
    phys = np.zeros((N, 1, Lx, Cp), dtype=np.float16)
    phys[:, 0, :, :C] = x.transpose(0, 2, 1).astype(np.float16)
    raw = L.pack_input(inp, x)
    # pack_input must agree with the manual staging (bitwise).
    manual = phys.astype("<f2").tobytes()
    check("pack_input staging == manual NCL staging", raw.tobytes() == manual,
          "len %d vs %d" % (len(raw), len(manual)))
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + raw.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_ent["buffer"]]
    got = L.unpack_output(out_ent, ob)
    return got, out_ent, res


def expect_err(name, fn, code_substr):
    """Run fn; assert it raises XmnpuError whose code/message contains code_substr."""
    try:
        fn()
    except XmnpuError as e:
        code = getattr(e, "code", None) or ""
        msg = str(e)
        ok = (code_substr in code) or (code_substr in msg)
        check(name, ok, "code=%r msg=%s" % (code, msg[:120]))
        return
    except Exception as e:  # noqa: BLE001
        check(name, False, "unexpected %s: %s" % (type(e).__name__, str(e)[:120]))
        return
    check(name, False, "no error raised (expected %s)" % code_substr)


# ---------------------------------------------------------------- model builders
def _conv1d_node(x, w, b, out, K, pads):
    return helper.make_node("Conv", [x, w, b], [out],
                            kernel_shape=[K], strides=[1], pads=list(pads))


def build_conv_pad(tmp, x, w, b, pads, mode="constant", cv=None):
    """Conv1d(pads=(1,1)) -> Pad(pads, mode). Returns model path + conv output L."""
    N, C, Lx = x.shape
    OC, Ci, K = w.shape
    convOL = (Lx + 1 + 1 - K - 1) // 1 + 1
    inits = {"w": np.asarray(w, np.float32), "b": np.asarray(b, np.float32),
             "pads": np.asarray(pads, np.int64)}
    inputs = ["conv", "pads"]
    if cv is not None:
        inits["cv"] = np.asarray(cv, np.float32)
        inputs.append("cv")
    node2 = helper.make_node("Pad", inputs, ["y"], mode=mode)
    path = os.path.join(tmp, "conv_pad_%d.onnx" % abs(hash(tuple(pads) + (mode,))))
    save_model(path, [_conv1d_node("x", "w", "b", "conv", K, (1, 1)), node2],
               [("x", TensorProto.FLOAT, [N, C, Lx])],
               [("y", TensorProto.FLOAT, [None, None, None])], inits)
    return path, convOL


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_pad1d_")
    rng = np.random.default_rng(20261226)

    def ncl_case(name, N, C, Lx, OC, K, pads, mode="constant", cv=None,
                 tol=2e-2, expect_ncl=True):
        """Conv1d -> Pad; compare against fp32 ref. Returns measured max err."""
        global MAX_ERR
        x = rng.standard_normal((N, C, Lx), dtype=np.float32)
        w = rng.standard_normal((OC, C, K), dtype=np.float32)
        b = rng.standard_normal((OC,), dtype=np.float32)
        path, convOL = build_conv_pad(tmp, x, w, b, pads, mode=mode, cv=cv)
        got, out_ent, res = lower_and_run(tmp, path, x)
        if expect_ncl:
            check("%s: output io NCL/NHWC" % name,
                  out_ent["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC",
                  "out=%s" % out_ent)
        ref_conv = ref_conv1d(x, w, b, pads=(1, 1))
        ref = ref_pad(ref_conv, pads, mode=mode)
        err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
        MAX_ERR = max(MAX_ERR, err)
        check("%s: shape %s" % (name, list(ref.shape)), got.shape == ref.shape,
              "got %s ref %s" % (got.shape, ref.shape))
        check("%s: max abs err %.5f <= %.4f" % (name, err, tol), err <= tol,
              "err=%.6f" % err)
        return err

    print("== 1) Conv1d->Pad 几何覆盖（constant 0） ==")
    # N=1, C 非对齐(3), L 奇(5), L 双侧非对称 (1,2)
    ncl_case("N1_C3_unalign_L5_asym", 1, 3, 5, 4, 3, [0, 0, 1, 0, 0, 2])
    # N=2, C 对齐(16), L 偶(4), L pad (1,1)
    ncl_case("N2_C16_align_L4_even", 2, 16, 4, 8, 3, [0, 0, 1, 0, 0, 1])
    # N pad 双侧 (1,1), 无 C/L pad
    ncl_case("Npad_both", 1, 4, 5, 6, 3, [1, 0, 0, 1, 0, 0])
    # C pad 非对齐 (1,2)，OC=4+3=7, Cp_out=16（不重对齐）
    ncl_case("Cpad_unalign", 1, 4, 5, 4, 3, [0, 1, 0, 0, 2, 0])
    # C pad 触发 Cp 重对齐：OC=16 (Cp=16) + c0=1,c1=1 -> OC=18, Cp_out=32
    ncl_case("Cpad_realign_16to32", 1, 5, 6, 16, 3, [0, 1, 0, 0, 1, 0], tol=3e-2)
    # C pad 重对齐 + L 非对称 + N pad 组合
    ncl_case("NCL_combined", 2, 5, 6, 16, 3, [1, 1, 2, 1, 1, 3], tol=3e-2)
    # L 奇 + 单侧 pad (0,3)
    ncl_case("L_odd_oneside", 1, 3, 7, 5, 3, [0, 0, 0, 0, 0, 3])
    # 全 0 pad（恒等），验证 copy 路径
    ncl_case("zero_pad_identity", 1, 4, 5, 4, 3, [0, 0, 0, 0, 0, 0])

    print("== 2) reflect 仅 L 轴正例 ==")
    # reflect-L (1,2)：N/C pad 必须为 0
    ncl_case("reflect_L_asym", 1, 4, 5, 6, 3, [0, 0, 1, 0, 0, 2], mode="reflect")
    # reflect-L 单侧
    ncl_case("reflect_L_oneside", 2, 3, 6, 5, 3, [0, 0, 0, 0, 0, 2], mode="reflect")

    print("== 3) 下游链 ==")

    def chain_case(name, make, tol=2e-2):
        """make() -> (model_path, input_x, fp32_reference). Arrays generated once
        so the model and the reference share identical weights."""
        global MAX_ERR
        path, x, ref = make()
        got, out_ent, res = lower_and_run(tmp, path, x)
        check("%s: output io NCL/NHWC" % name,
              out_ent["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC",
              "out=%s" % out_ent)
        ref = np.asarray(ref, np.float32)
        err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
        MAX_ERR = max(MAX_ERR, err)
        check("%s: shape %s" % (name, list(ref.shape)), got.shape == ref.shape,
              "got %s ref %s" % (got.shape, ref.shape))
        check("%s: max abs err %.5f <= %.4f" % (name, err, tol), err <= tol, "err=%.6f" % err)

    # Conv1d -> Pad -> Conv1d
    def make_conv_pad_conv():
        N, C, Lx = 1, 3, 5
        x = rng.standard_normal((N, C, Lx), dtype=np.float32)
        w1 = rng.standard_normal((6, C, 3), dtype=np.float32)
        b1 = rng.standard_normal((6,), dtype=np.float32)
        w2 = rng.standard_normal((4, 6, 3), dtype=np.float32)
        b2 = rng.standard_normal((4,), dtype=np.float32)
        pads = [0, 0, 1, 0, 0, 1]
        inits = {"w1": w1, "b1": b1, "w2": w2, "b2": b2,
                 "pads": np.asarray(pads, np.int64)}
        nodes = [_conv1d_node("x", "w1", "b1", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads"], ["p"], mode="constant"),
                 helper.make_node("Conv", ["p", "w2", "b2"], ["y"],
                                  kernel_shape=[3], strides=[1], pads=[1, 1])]
        path = os.path.join(tmp, "chain_conv_pad_conv.onnx")
        save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                   [("y", TensorProto.FLOAT, [None, None, None])], inits)
        c1 = ref_conv1d(x, w1, b1, pads=(1, 1))
        p = ref_pad(c1, pads)
        ref = ref_conv1d(p, w2, b2, pads=(1, 1))
        return path, x, ref

    chain_case("Conv1d_Pad_Conv1d", make_conv_pad_conv)

    # Conv1d -> Pad -> Relu
    def make_conv_pad_relu():
        N, C, Lx = 1, 4, 5
        x = rng.standard_normal((N, C, Lx), dtype=np.float32)
        w = rng.standard_normal((5, C, 3), dtype=np.float32)
        b = rng.standard_normal((5,), dtype=np.float32)
        pads = [0, 0, 1, 0, 0, 2]
        inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64)}
        nodes = [_conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads"], ["p"], mode="constant"),
                 helper.make_node("Relu", ["p"], ["y"])]
        path = os.path.join(tmp, "chain_conv_pad_relu.onnx")
        save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                   [("y", TensorProto.FLOAT, [None, None, None])], inits)
        c1 = ref_conv1d(x, w, b, pads=(1, 1))
        ref = ref_relu(ref_pad(c1, pads))
        return path, x, ref

    chain_case("Conv1d_Pad_Relu", make_conv_pad_relu)

    # Conv1d -> Pad -> MaxPool1d (k=2, stride=2)
    def make_conv_pad_maxpool():
        N, C, Lx = 1, 4, 5
        x = rng.standard_normal((N, C, Lx), dtype=np.float32)
        w = rng.standard_normal((4, C, 3), dtype=np.float32)
        b = rng.standard_normal((4,), dtype=np.float32)
        pads = [0, 0, 1, 0, 0, 2]  # convOL=5 -> pad L (1,2) -> OL'=8 (even)
        inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64)}
        nodes = [_conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads"], ["p"], mode="constant"),
                 helper.make_node("MaxPool", ["p"], ["y"],
                                  kernel_shape=[2], strides=[2])]
        path = os.path.join(tmp, "chain_conv_pad_maxpool.onnx")
        save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                   [("y", TensorProto.FLOAT, [None, None, None])], inits)
        c1 = ref_conv1d(x, w, b, pads=(1, 1))
        p = ref_pad(c1, pads)
        ref = ref_maxpool1d(p, 2, stride=2)
        return path, x, ref

    chain_case("Conv1d_Pad_MaxPool1d", make_conv_pad_maxpool)

    # Conv1d -> Pad -> AveragePool1d (k=2, stride=2)
    def make_conv_pad_avgpool():
        N, C, Lx = 1, 4, 5
        x = rng.standard_normal((N, C, Lx), dtype=np.float32)
        w = rng.standard_normal((4, C, 3), dtype=np.float32)
        b = rng.standard_normal((4,), dtype=np.float32)
        pads = [0, 0, 1, 0, 0, 2]
        inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64)}
        nodes = [_conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads"], ["p"], mode="constant"),
                 helper.make_node("AveragePool", ["p"], ["y"],
                                  kernel_shape=[2], strides=[2])]
        path = os.path.join(tmp, "chain_conv_pad_avgpool.onnx")
        save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                   [("y", TensorProto.FLOAT, [None, None, None])], inits)
        c1 = ref_conv1d(x, w, b, pads=(1, 1))
        p = ref_pad(c1, pads)
        ref = ref_avgpool1d(p, 2, stride=2)
        return path, x, ref

    chain_case("Conv1d_Pad_AveragePool1d", make_conv_pad_avgpool)

    # Conv1d -> Pad -> BatchNormalization (rank-3 NCL)
    def make_conv_pad_bn():
        N, C, Lx = 1, 4, 5
        x = rng.standard_normal((N, C, Lx), dtype=np.float32)
        w = rng.standard_normal((6, C, 3), dtype=np.float32)
        b = rng.standard_normal((6,), dtype=np.float32)
        OC = 6
        pads = [0, 0, 1, 0, 0, 1]  # convOL=5 -> OL'=7
        scale = rng.standard_normal((OC,), dtype=np.float32)
        bias = rng.standard_normal((OC,), dtype=np.float32)
        mean = rng.standard_normal((OC,), dtype=np.float32)
        var = np.abs(rng.standard_normal((OC,), dtype=np.float32)) + 0.5
        inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64),
                 "scale": scale, "bias": bias, "mean": mean, "var": var}
        nodes = [_conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads"], ["p"], mode="constant"),
                 helper.make_node("BatchNormalization",
                                  ["p", "scale", "bias", "mean", "var"], ["y"],
                                  epsilon=1e-5)]
        path = os.path.join(tmp, "chain_conv_pad_bn.onnx")
        save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                   [("y", TensorProto.FLOAT, [None, None, None])], inits)
        c1 = ref_conv1d(x, w, b, pads=(1, 1))
        p = ref_pad(c1, pads)
        ref = ref_bn1d(p, scale, bias, mean, var, eps=1e-5)
        return path, x, ref

    chain_case("Conv1d_Pad_BN1d", make_conv_pad_bn)

    print("== 4) 负例 fail-closed ==")

    # edge 模式带 N pad -> E_LOWERING（edge 仅支持 L 轴；L 轴正例见 modes 测试）
    def neg_edge():
        N, C, Lx = 1, 4, 5
        x = rng.standard_normal((N, C, Lx), dtype=np.float32)
        w = rng.standard_normal((4, C, 3), dtype=np.float32)
        b = rng.standard_normal((4,), dtype=np.float32)
        pads = [1, 0, 1, 0, 0, 1]  # N pad=1 -> edge fail-closed
        inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64)}
        nodes = [_conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads"], ["y"], mode="edge")]
        path = os.path.join(tmp, "neg_edge.onnx")
        save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                   [("y", TensorProto.FLOAT, [None, None, None])], inits)
        g = import_onnx(path, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")

    expect_err("neg: edge mode with N pad -> E_LOWERING", neg_edge, "E_LOWERING")

    # constant_value != 0 带 C pad -> E_LOWERING（非零仅支持 L 轴；L 轴正例见 modes 测试）
    def neg_nonzero():
        N, C, Lx = 1, 4, 5
        x = rng.standard_normal((N, C, Lx), dtype=np.float32)
        w = rng.standard_normal((4, C, 3), dtype=np.float32)
        b = rng.standard_normal((4,), dtype=np.float32)
        pads = [0, 1, 1, 0, 0, 1]  # C pad=1 -> constant_value!=0 fail-closed
        inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64),
                 "cv": np.asarray(3.0, np.float32)}
        nodes = [_conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads", "cv"], ["y"], mode="constant")]
        path = os.path.join(tmp, "neg_nonzero.onnx")
        save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                   [("y", TensorProto.FLOAT, [None, None, None])], inits)
        g = import_onnx(path, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")

    expect_err("neg: constant_value!=0 with C pad -> E_LOWERING", neg_nonzero, "E_LOWERING")

    # 负 pads -> E_ATTR_VALUE（importer 捕获）
    def neg_negpads():
        N, C, Lx = 1, 4, 5
        x = rng.standard_normal((N, C, Lx), dtype=np.float32)
        w = rng.standard_normal((4, C, 3), dtype=np.float32)
        b = rng.standard_normal((4,), dtype=np.float32)
        pads = [0, 0, -1, 0, 0, 1]
        inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64)}
        nodes = [_conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads"], ["y"], mode="constant")]
        path = os.path.join(tmp, "neg_negpads.onnx")
        save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                   [("y", TensorProto.FLOAT, [None, None, None])], inits)
        g = import_onnx(path, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")

    expect_err("neg: negative pads -> E_ATTR_VALUE", neg_negpads, "E_ATTR_VALUE")

    # rank-5 输入 -> E_LOWERING（rank 不支持）
    def neg_rank5():
        # rank-5 graph input 仅被 Pad 消费（不 lift），lowering rank-5 fail-closed
        pads = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
        inits = {"pads": np.asarray(pads, np.int64)}
        nodes = [helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant")]
        path = os.path.join(tmp, "neg_rank5.onnx")
        save_model(path, nodes, [("x", TensorProto.FLOAT, [1, 2, 1, 3, 1])],
                   [("y", TensorProto.FLOAT, [None] * 5)], inits)
        g = import_onnx(path, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")

    expect_err("neg: rank-5 -> E_LOWERING", neg_rank5, "E_LOWERING")

    # f64 (DOUBLE) 输入 -> fail-closed（dtype 不支持）
    def neg_f64():
        N, C, Lx = 1, 4, 5
        x = rng.standard_normal((N, C, Lx), dtype=np.float32)
        w = rng.standard_normal((4, C, 3), dtype=np.float32)
        b = rng.standard_normal((4,), dtype=np.float32)
        pads = [0, 0, 1, 0, 0, 1]
        inits = {"w": w.astype(np.float64), "b": b.astype(np.float64),
                 "pads": np.asarray(pads, np.int64)}
        nodes = [helper.make_node("Conv", ["x", "w", "b"], ["c1"],
                                  kernel_shape=[3], strides=[1], pads=[1, 1]),
                 helper.make_node("Pad", ["c1", "pads"], ["y"], mode="constant")]
        path = os.path.join(tmp, "neg_f64.onnx")
        save_model(path, nodes, [("x", TensorProto.DOUBLE, [N, C, Lx])],
                   [("y", TensorProto.DOUBLE, [None, None, None])], inits)
        g = import_onnx(path, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")

    expect_err("neg: f64 dtype -> fail-closed", neg_f64, "E_")

    print("\n实测最大绝对误差（全部用例）: %.6f" % MAX_ERR)
    print("RESULT: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())