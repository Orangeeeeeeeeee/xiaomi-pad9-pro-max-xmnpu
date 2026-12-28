#!/usr/bin/env python3
"""P1 rank-3 NCL (1-D) 逐点通道偏置广播主机 lowering 测试（Stage B 补全）。

覆盖 rank-3 NCL [N,C,L] f16 逐点 Add/Sub/Mul 的常量通道偏置广播：
常量形状 [C,1] 或 [1,C,1]（ONNX 广播到 X [N,C,L]，输出 [N,C,L]），
物理布局 NHWC [N,1,L,Cp]（N*L 行 × Cp，每行 = C 个偏置值 + (Cp-C) 零填充）。
上游链路：Conv1d / BatchNormalization1d（standalone 与 fold 进 Conv）/
MaxPool1d / GlobalAveragePool1d；回归：标量广播、双 ncl1d、Relu。
负例验证 fail-closed（不支持广播形状、C 不匹配、dtype、rank5、NLC/NCL 混用）。
用独立 numpy fp32 参考 + GC interpret 对拍（f16 容差 ATOL=2e-2，与
ncl1d_act/bn1d 测试同口径），并报告最大误差。

注：位置/批次广播（[C,L]/[1,C,L]/[1,1,L]/[N,C,1]，常量）已在 Stage C 实现，
正例与负例见 tools/test_xmnpu_onnx_ncl1d_bcast_pos.py。

运行：tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_bcast.py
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

# f16 累加容差（与 conv1d/bn1d/ncl1d_act 测试一致口径）
ATOL = 2e-2

_PASS = 0
_FAIL = 0
_MAX_ERR = 0.0


def _report(name, ok, detail=""):
    global _PASS, _FAIL, _MAX_ERR
    if ok:
        _PASS += 1
        print("  PASS  %-52s %s" % (name, detail))
    else:
        _FAIL += 1
        print("  FAIL  %-52s %s" % (name, detail))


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


def ref_maxpool1d(x, k, stride=1, pads=(0, 0)):
    x = np.asarray(x, np.float32)
    N, C, Lx = x.shape
    pl, pr = pads
    xpad = np.pad(x, ((0, 0), (0, 0), (pl, pr)), constant_values=-np.inf)
    OL = (Lx + pl + pr - k) // stride + 1
    y = np.full((N, C, OL), -np.inf, dtype=np.float32)
    for n in range(N):
        for c in range(C):
            for i in range(OL):
                y[n, c, i] = xpad[n, c, i * stride:i * stride + k].max()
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


def _bias_shape(kind, OC):
    """[C,1] -> kind='C1'; [1,C,1] -> kind='1C1'."""
    return (OC, 1) if kind == "C1" else (1, OC, 1)


# ---------------------------------------------------------------- 正例
def positive_cases(tmp):
    global _MAX_ERR
    rng = np.random.default_rng(1234)

    def check(name, got, ref):
        global _MAX_ERR
        e = _maxerr(got, ref)
        _MAX_ERR = max(_MAX_ERR, e)
        _report(name, e < ATOL, "err=%.6f" % e)

    # --- Conv1d -> Add/Sub/Mul × 常量 [C,1]/[1,C,1] × N/C 对齐/非对齐 × 奇偶 L ---
    # (op, bias kind, N, C_in, OC, L_in)；Conv k=3,pad=1,stride=1 -> OL=L_in
    chain_cases = [
        ("Add", "C1", 1, 5, 5, 7),      # 奇 L，C 非对齐 (Cp=16)
        ("Add", "C1", 2, 8, 8, 6),      # 偶 L，N=2
        ("Add", "C1", 1, 1, 1, 5),      # C=1（退化为标量广播路径）
        ("Add", "C1", 2, 16, 16, 7),    # C=16 对齐 (Cp=16，无填充)
        ("Add", "C1", 1, 17, 17, 6),    # C=17 非对齐 (Cp=32，15 个填充)
        ("Add", "1C1", 2, 5, 5, 11),    # [1,C,1]，奇 L
        ("Add", "1C1", 1, 8, 8, 7),     # [1,C,1]
        ("Sub", "C1", 2, 5, 5, 6),      # Sub 偶 L
        ("Sub", "C1", 1, 16, 16, 7),    # Sub C 对齐
        ("Sub", "1C1", 1, 5, 5, 7),     # Sub [1,C,1]
        ("Mul", "C1", 2, 8, 8, 11),     # Mul 奇 L，N=2
        ("Mul", "C1", 1, 1, 1, 5),      # Mul C=1
        ("Mul", "1C1", 1, 8, 8, 6),     # Mul [1,C,1] 偶 L
    ]
    for (op, kind, N, C, OC, Lseq) in chain_cases:
        x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
        w = rng.standard_normal((OC, C, 3)).astype(np.float32)
        bias = rng.standard_normal((OC,)).astype(np.float32)
        pl = 1
        conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                                strides=[1], pads=[pl, pl], group=1)
        elem = helper.make_node(op, ["conv", "bias"], ["y"])
        p = save_model(os.path.join(tmp, "chain_%s_%s_%d_%d_%d.onnx" % (op, kind, N, C, Lseq)),
                       [conv, elem], [("x", TensorProto.FLOAT, [N, C, Lseq])],
                       [("y", TensorProto.FLOAT, [N, OC, Lseq])],
                       {"w": w, "bias": bias.reshape(_bias_shape(kind, OC))})
        got = run(p, x)
        base = ref_conv1d(x, w, None, stride=1, pads=(pl, pl))
        bv = bias.reshape(1, -1, 1)
        ref = {"Add": base + bv, "Sub": base - bv, "Mul": base * bv}[op]
        check("%s bias%s N=%d C=%d L=%d" % (op, kind, N, C, Lseq), got, ref)

    # --- 常量在第一个操作数：Add(bias, conv) / Sub(bias, conv)（Sub 语义 = bias - x）---
    N, C, Lseq = 1, 5, 7
    x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
    w = rng.standard_normal((C, C, 3)).astype(np.float32)
    bias = rng.standard_normal((C,)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                            strides=[1], pads=[1, 1], group=1)
    base = ref_conv1d(x, w, None, stride=1, pads=(1, 1))
    bv = bias.reshape(1, -1, 1)
    add_first = helper.make_node("Add", ["bias", "conv"], ["y"])
    p = save_model(os.path.join(tmp, "add_bias_first.onnx"), [conv, add_first],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])],
                   {"w": w, "bias": bias.reshape(C, 1)})
    check("Add(bias[C,1], conv) 常量在前", run(p, x), base + bv)
    sub_first = helper.make_node("Sub", ["bias", "conv"], ["y"])
    p = save_model(os.path.join(tmp, "sub_bias_first.onnx"), [conv, sub_first],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])],
                   {"w": w, "bias": bias.reshape(1, C, 1)})
    check("Sub(bias[1,C,1], conv) 常量在前", run(p, x), bv - base)

    # --- GlobalAveragePool1d -> Add(bias[C,1])：L=1 输出 [N,C,1] ---
    for (N, C) in [(1, 5), (2, 8)]:
        x = rng.standard_normal((N, C, 7)).astype(np.float32)
        bias = rng.standard_normal((C,)).astype(np.float32)
        gap = helper.make_node("GlobalAveragePool", ["x"], ["g"])
        add = helper.make_node("Add", ["g", "bias"], ["y"])
        p = save_model(os.path.join(tmp, "gap_add_%d_%d.onnx" % (N, C)), [gap, add],
                       [("x", TensorProto.FLOAT, [N, C, 7])],
                       [("y", TensorProto.FLOAT, [N, C, 1])],
                       {"bias": bias.reshape(C, 1)})
        check("GAP1d->Add(bias[C,1]) N=%d C=%d" % (N, C),
              run(p, x), ref_gap1d(x) + bias.reshape(1, -1, 1))

    # --- BatchNormalization1d（standalone，图输入）-> Add(bias[C,1]) ---
    for (N, C, Lseq) in [(1, 5, 7), (2, 8, 6)]:
        x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
        scale = rng.standard_normal((C,)).astype(np.float32) + 1.0
        b = rng.standard_normal((C,)).astype(np.float32)
        mean = rng.standard_normal((C,)).astype(np.float32)
        var = np.abs(rng.standard_normal((C,)).astype(np.float32)) + 0.5
        bias2 = rng.standard_normal((C,)).astype(np.float32)
        bn = helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["bn"],
                              epsilon=1e-5)
        add = helper.make_node("Add", ["bn", "bias"], ["y"])
        p = save_model(os.path.join(tmp, "bn_add_%d_%d_%d.onnx" % (N, C, Lseq)),
                       [bn, add], [("x", TensorProto.FLOAT, [N, C, Lseq])],
                       [("y", TensorProto.FLOAT, [N, C, Lseq])],
                       {"s": scale, "b": b, "m": mean, "v": var,
                        "bias": bias2.reshape(C, 1)})
        check("BN1d->Add(bias[C,1]) N=%d C=%d L=%d" % (N, C, Lseq),
              run(p, x), ref_bn1d(x, scale, b, mean, var) + bias2.reshape(1, -1, 1))

    # --- Conv1d -> BN1d（fold 进 Conv）-> Add(bias[1,C,1]) ---
    N, C, Lseq = 1, 5, 7
    x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
    w = rng.standard_normal((C, C, 3)).astype(np.float32)
    scale = rng.standard_normal((C,)).astype(np.float32) + 1.0
    b = rng.standard_normal((C,)).astype(np.float32)
    mean = rng.standard_normal((C,)).astype(np.float32)
    var = np.abs(rng.standard_normal((C,)).astype(np.float32)) + 0.5
    bias2 = rng.standard_normal((C,)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                            strides=[1], pads=[1, 1], group=1)
    bn = helper.make_node("BatchNormalization", ["conv", "s", "b", "m", "v"], ["bn"],
                          epsilon=1e-5)
    add = helper.make_node("Add", ["bn", "bias"], ["y"])
    p = save_model(os.path.join(tmp, "conv_bn_add.onnx"), [conv, bn, add],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])],
                   {"w": w, "s": scale, "b": b, "m": mean, "v": var,
                    "bias": bias2.reshape(1, C, 1)})
    check("Conv1d->BN1d(fold)->Add(bias[1,C,1])",
          run(p, x), ref_bn1d(ref_conv1d(x, w, None, stride=1, pads=(1, 1)),
                              scale, b, mean, var) + bias2.reshape(1, -1, 1))

    # --- MaxPool1d -> Mul(bias[1,C,1]) ---
    N, C, Lseq, K, S = 2, 5, 7, 2, 2
    x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
    bias = rng.standard_normal((C,)).astype(np.float32)
    OL = (Lseq - K) // S + 1
    pool = helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[K], strides=[S])
    mul = helper.make_node("Mul", ["p", "bias"], ["y"])
    p = save_model(os.path.join(tmp, "pool_mul.onnx"), [pool, mul],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, OL])],
                   {"bias": bias.reshape(1, C, 1)})
    check("MaxPool1d->Mul(bias[1,C,1]) N=%d C=%d" % (N, C),
          run(p, x), ref_maxpool1d(x, K, stride=S) * bias.reshape(1, -1, 1))

    # --- 回归：标量常量广播（既有行为不变）---
    N, C, Lseq = 1, 5, 7
    x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
    w = rng.standard_normal((C, C, 3)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                            strides=[1], pads=[1, 1], group=1)
    base = ref_conv1d(x, w, None, stride=1, pads=(1, 1))
    for (op, sv) in [("Add", 0.5), ("Sub", 0.25), ("Mul", 2.0)]:
        elem = helper.make_node(op, ["conv", "s"], ["y"])
        p = save_model(os.path.join(tmp, "reg_scalar_%s.onnx" % op), [conv, elem],
                       [("x", TensorProto.FLOAT, [N, C, Lseq])],
                       [("y", TensorProto.FLOAT, [N, C, Lseq])],
                       {"w": w, "s": np.float32(sv)})
        ref = {"Add": base + sv, "Sub": base - sv, "Mul": base * sv}[op]
        check("回归 %s(conv, scalar)" % op, run(p, x), ref)

    # --- 回归：双 ncl1d 张量相加（Conv1d + Conv1d）---
    w2 = rng.standard_normal((C, C, 3)).astype(np.float32)
    conv2 = helper.make_node("Conv", ["x", "w2"], ["conv2"], kernel_shape=[3],
                             strides=[1], pads=[1, 1], group=1)
    addn = helper.make_node("Add", ["conv", "conv2"], ["y"])
    p = save_model(os.path.join(tmp, "reg_dual.onnx"), [conv, conv2, addn],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])], {"w": w, "w2": w2})
    check("回归 Add(conv, conv) 双 ncl1d",
          run(p, x), base + ref_conv1d(x, w2, None, stride=1, pads=(1, 1)))

    # --- 回归：Conv1d -> Relu（ncl1d 激活不变）---
    relu = helper.make_node("Relu", ["conv"], ["y"])
    p = save_model(os.path.join(tmp, "reg_relu.onnx"), [conv, relu],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, Lseq])], {"w": w})
    check("回归 Conv1d->Relu", run(p, x), np.maximum(base, 0.0))


# ---------------------------------------------------------------- 负例 (fail-closed)
def negative_cases(tmp):
    rng = np.random.default_rng(99)
    N, C, Lseq, OC, K = 1, 5, 7, 6, 3
    x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
    w = rng.standard_normal((OC, C, K)).astype(np.float32)
    pl = (K - 1) // 2

    def conv_add(bias_arr, tag, codes, x_in=None, out_shape=None):
        xi = x if x_in is None else x_in
        xin_shape = [xi.shape[0], xi.shape[1], xi.shape[2]] if xi.ndim == 3 else list(xi.shape)
        conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                                strides=[1], pads=[pl, pl], group=1)
        add = helper.make_node("Add", ["conv", "bias"], ["y"])
        p = save_model(os.path.join(tmp, "neg_%s.onnx" % tag), [conv, add],
                       [("x", TensorProto.FLOAT, xin_shape)],
                       [("y", TensorProto.FLOAT, out_shape or [N, OC, Lseq])],
                       {"w": w, "bias": np.asarray(bias_arr)})
        return lambda: run(p, xi)

    # 不支持的广播形状（ONNX 可广播但 P1 未实现 -> E_LOWERING）
    # 注：[C,L]/[1,C,L]/[1,1,L]/[N,C,1](N>1) 常量广播已在 Stage C 实现，
    # 正例见 tools/test_xmnpu_onnx_ncl1d_bcast_pos.py；此处仅保留仍未支持的形状。
    expect_err("Add ncl1d + [1,C] (C==L 可广播) fail-closed",
               conv_add(rng.standard_normal((1, Lseq)).astype(np.float32), "1c",
                        {"E_LOWERING"}), {"E_LOWERING"})
    # Q18 (LayerNorm NCL1d) 使 rank-1 [L] 成为受支持的位置偏置广播；当 C_out!=L 时
    # 长度==L 的 rank-1 不再是“歧义 C”，而是按 [L] 接受。保留 C!=L 的 fail-closed 用例。
    try:
        conv_n = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                                  strides=[1], pads=[pl, pl], group=1)
        add_n = helper.make_node("Add", ["conv", "bias"], ["y"])
        y = run(save_model(os.path.join(tmp, "ok_r1L.onnx"), [conv_n, add_n],
                           [("x", TensorProto.FLOAT, [N, C, Lseq])],
                           [("y", TensorProto.FLOAT, [N, OC, Lseq])],
                           {"w": w, "bias": rng.standard_normal((Lseq,)).astype(np.float32)}), x)
        _report("Add ncl1d + rank-1 [L] position bias accepted (Q18)", y.shape == (N, OC, Lseq),
                "shape=%s" % (y.shape,))
    except Exception as ex:
        _report("Add ncl1d + rank-1 [L] position bias accepted (Q18)", False,
                "%s: %s" % (type(ex).__name__, ex))
    expect_err("Add ncl1d + rank-1 [C] (C!=L) fail-closed",
               conv_add(rng.standard_normal((OC,)).astype(np.float32), "r1b",
                        {"E_SHAPE_INFER", "E_LOWERING"}), {"E_SHAPE_INFER", "E_LOWERING"})
    expect_err("Add ncl1d + [N,1,1] (N>1) fail-closed",
               conv_add(rng.standard_normal((2, 1, 1)).astype(np.float32), "n11",
                        {"E_LOWERING"},
                        x_in=rng.standard_normal((2, C, Lseq)).astype(np.float32),
                        out_shape=[2, OC, Lseq]), {"E_LOWERING"})

    # C 不匹配（导入期形状推导即拒绝）
    expect_err("Add ncl1d + [3,1] C 不匹配 fail-closed",
               conv_add(rng.standard_normal((3, 1)).astype(np.float32), "cm1",
                        {"E_SHAPE_INFER", "E_LOWERING"}), {"E_SHAPE_INFER", "E_LOWERING"})
    expect_err("Add ncl1d + [1,3,1] C 不匹配 fail-closed",
               conv_add(rng.standard_normal((1, 3, 1)).astype(np.float32), "cm2",
                        {"E_SHAPE_INFER", "E_LOWERING"}), {"E_SHAPE_INFER", "E_LOWERING"})

    # dtype：f64 常量与 f32 张量混用
    expect_err("Add ncl1d + f64 bias fail-closed",
               conv_add(rng.standard_normal((OC, 1)).astype(np.float64), "f64",
                        {"E_DTYPE", "E_LOWERING", "E_SHAPE_INFER"}),
               {"E_DTYPE", "E_LOWERING", "E_SHAPE_INFER"})

    # rank-5 输出（不支持的 rank）
    x5 = rng.standard_normal((1, C, 1, 1, Lseq)).astype(np.float32)
    add5 = helper.make_node("Add", ["x", "s"], ["y"])
    p = save_model(os.path.join(tmp, "neg_rank5.onnx"), [add5],
                   [("x", TensorProto.FLOAT, [1, C, 1, 1, Lseq])],
                   [("y", TensorProto.FLOAT, [1, C, 1, 1, Lseq])],
                   {"s": np.float32(0.5)})
    expect_err("Add rank-5 fail-closed", lambda: run(p, x5),
                {"E_LOWERING", "E_SHAPE_INFER"})

    # NLC/NCL 混用：NLC rank-3 图输入（仅被 Add 消费，不 lift）+ ncl1d Conv 输出
    # 令 L==OC 使形状可广播，触发 lowering 的 mixed-layout fail-closed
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
    tmp = tempfile.mkdtemp(prefix="test_ncl1d_bcast_")
    try:
        print("== 正例：rank-3 NCL 通道偏置广播 [C,1]/[1,C,1] ==")
        positive_cases(tmp)
        print("== 负例：fail-closed ==")
        negative_cases(tmp)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n%d passed, %d failed; 正例最大误差 %.6f (f16 容差 ATOL=%.0e)"
          % (_PASS, _FAIL, _MAX_ERR, ATOL))
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())