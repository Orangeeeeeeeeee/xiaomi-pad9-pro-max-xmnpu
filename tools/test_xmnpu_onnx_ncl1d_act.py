#!/usr/bin/env python3
"""P1 rank-3 NCL (1-D) 逐点激活链路主机 lowering 测试。

覆盖 Conv1d / MaxPool1d / AveragePool1d / GlobalAveragePool1d / BatchNormalization1d
→ Relu 的 rank-3 NCL 链，以及 rank-3 NCL 上的 Add/Sub/Mul（标量广播、双 ncl1d 张量）。
用独立 numpy fp32 参考 + GC interpret 对拍（f16 容差）。负例验证 fail-closed。

运行：tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_act.py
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

# f16 累加容差（与 conv1d/bn1d 测试一致口径）
ATOL = 2e-2

_PASS = 0
_FAIL = 0


def _report(name, ok, detail=""):
    global _PASS, _FAIL
    if ok:
        _PASS += 1
        print("  PASS  %-44s %s" % (name, detail))
    else:
        _FAIL += 1
        print("  FAIL  %-44s %s" % (name, detail))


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


def ref_avgpool1d(x, k, stride=1, pads=(0, 0), count_include_pad=True):
    x = np.asarray(x, np.float32)
    N, C, Lx = x.shape
    pl, pr = pads
    xpad = np.pad(x, ((0, 0), (0, 0), (pl, pr)), constant_values=0.0)
    OL = (Lx + pl + pr - k) // stride + 1
    y = np.zeros((N, C, OL), dtype=np.float32)
    for n in range(N):
        for c in range(C):
            for i in range(OL):
                win = xpad[n, c, i * stride:i * stride + k]
                if count_include_pad:
                    y[n, c, i] = win.sum() / k
                else:
                    valid = (win != 0.0).sum()
                    y[n, c, i] = win.sum() / max(valid, 1)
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


# ---------------------------------------------------------------- 正例
def positive_cases(tmp):
    rng = np.random.default_rng(1234)

    # --- Conv1d -> Relu：N=1/2、奇偶 L、C 对齐 ---
    for (N, C, Lseq, OC, K) in [(1, 5, 7, 6, 3), (2, 8, 6, 8, 3), (1, 1, 5, 4, 3),
                                (2, 5, 11, 7, 3)]:
        x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
        w = rng.standard_normal((OC, C, K)).astype(np.float32)
        b = rng.standard_normal((OC,)).astype(np.float32)
        pl = (K - 1) // 2
        OL = Lseq  # pad=1,k=3,stride=1 -> same L
        conv = helper.make_node("Conv", ["x", "w", "b"], ["conv"], kernel_shape=[K],
                                strides=[1], pads=[pl, pl], group=1)
        relu = helper.make_node("Relu", ["conv"], ["y"])
        p = save_model(os.path.join(tmp, "conv_relu_%d_%d_%d.onnx" % (N, C, Lseq)),
                       [conv, relu], [("x", TensorProto.FLOAT, [N, C, Lseq])],
                       [("y", TensorProto.FLOAT, [N, OC, OL])], {"w": w, "b": b})
        got = run(p, x)
        ref = np.maximum(ref_conv1d(x, w, b, stride=1, pads=(pl, pl)), 0.0)
        e = _maxerr(got, ref)
        _report("Conv1d->Relu N=%d C=%d L=%d" % (N, C, Lseq), e < ATOL, "err=%.6f" % e)

    # --- MaxPool1d -> Relu（pads=0，奇数 L）---
    for (N, C, Lseq, K, S) in [(1, 5, 7, 2, 2), (2, 8, 6, 3, 1), (1, 4, 9, 2, 1)]:
        x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
        OL = (Lseq - K) // S + 1
        pool = helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[K], strides=[S])
        relu = helper.make_node("Relu", ["p"], ["y"])
        p = save_model(os.path.join(tmp, "maxpool_relu_%d_%d_%d.onnx" % (N, C, Lseq)),
                       [pool, relu], [("x", TensorProto.FLOAT, [N, C, Lseq])],
                       [("y", TensorProto.FLOAT, [N, C, OL])], {})
        got = run(p, x)
        ref = np.maximum(ref_maxpool1d(x, K, stride=S), 0.0)
        e = _maxerr(got, ref)
        _report("MaxPool1d->Relu N=%d C=%d L=%d k=%d" % (N, C, Lseq, K), e < ATOL, "err=%.6f" % e)

    # --- AveragePool1d -> Relu（pads=0）---
    for (N, C, Lseq, K, S) in [(1, 5, 7, 2, 2), (2, 8, 6, 3, 1), (1, 4, 8, 2, 2)]:
        x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
        OL = (Lseq - K) // S + 1
        pool = helper.make_node("AveragePool", ["x"], ["p"], kernel_shape=[K], strides=[S])
        relu = helper.make_node("Relu", ["p"], ["y"])
        p = save_model(os.path.join(tmp, "avgpool_relu_%d_%d_%d.onnx" % (N, C, Lseq)),
                       [pool, relu], [("x", TensorProto.FLOAT, [N, C, Lseq])],
                       [("y", TensorProto.FLOAT, [N, C, OL])], {})
        got = run(p, x)
        ref = np.maximum(ref_avgpool1d(x, K, stride=S), 0.0)
        e = _maxerr(got, ref)
        _report("AveragePool1d->Relu N=%d C=%d L=%d k=%d" % (N, C, Lseq, K), e < ATOL, "err=%.6f" % e)

    # --- GlobalAveragePool1d -> Relu ---
    for (N, C, Lseq) in [(1, 5, 7), (2, 8, 6), (1, 3, 11)]:
        x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
        gap = helper.make_node("GlobalAveragePool", ["x"], ["g"])
        relu = helper.make_node("Relu", ["g"], ["y"])
        p = save_model(os.path.join(tmp, "gap_relu_%d_%d_%d.onnx" % (N, C, Lseq)),
                       [gap, relu], [("x", TensorProto.FLOAT, [N, C, Lseq])],
                       [("y", TensorProto.FLOAT, [N, C, 1])], {})
        got = run(p, x)
        ref = np.maximum(ref_gap1d(x), 0.0)
        e = _maxerr(got, ref)
        _report("GAP1d->Relu N=%d C=%d L=%d" % (N, C, Lseq), e < ATOL, "err=%.6f" % e)

    # --- BatchNormalization1d -> Relu ---
    for (N, C, Lseq) in [(1, 5, 7), (2, 8, 6), (1, 4, 11)]:
        x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
        scale = rng.standard_normal((C,)).astype(np.float32) + 1.0
        bias = rng.standard_normal((C,)).astype(np.float32)
        mean = rng.standard_normal((C,)).astype(np.float32)
        var = np.abs(rng.standard_normal((C,)).astype(np.float32)) + 0.5
        bn = helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["bn"],
                              epsilon=1e-5)
        relu = helper.make_node("Relu", ["bn"], ["y"])
        p = save_model(os.path.join(tmp, "bn_relu_%d_%d_%d.onnx" % (N, C, Lseq)),
                       [bn, relu], [("x", TensorProto.FLOAT, [N, C, Lseq])],
                       [("y", TensorProto.FLOAT, [N, C, Lseq])],
                       {"s": scale, "b": bias, "m": mean, "v": var})
        got = run(p, x)
        ref = np.maximum(ref_bn1d(x, scale, bias, mean, var), 0.0)
        e = _maxerr(got, ref)
        _report("BN1d->Relu N=%d C=%d L=%d" % (N, C, Lseq), e < ATOL, "err=%.6f" % e)

    # --- Stage B: Conv1d -> Relu -> Add(标量常量) ---
    N, C, Lseq, OC, K = 1, 5, 7, 6, 3
    x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
    w = rng.standard_normal((OC, C, K)).astype(np.float32)
    b = rng.standard_normal((OC,)).astype(np.float32)
    pl = (K - 1) // 2
    conv = helper.make_node("Conv", ["x", "w", "b"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)
    relu = helper.make_node("Relu", ["conv"], ["relu"])
    add = helper.make_node("Add", ["relu", "s"], ["y"])
    p = save_model(os.path.join(tmp, "conv_relu_add_scalar.onnx"), [conv, relu, add],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, OC, Lseq])],
                   {"w": w, "b": b, "s": np.float32(0.5)})
    got = run(p, x)
    ref = np.maximum(ref_conv1d(x, w, b, stride=1, pads=(pl, pl)), 0.0) + 0.5
    e = _maxerr(got, ref)
    _report("Conv1d->Relu->Add(scalar)", e < ATOL, "err=%.6f" % e)

    # --- Stage B: 两个 ncl1d 张量相加 (Conv1d + Conv1d) ---
    w2 = rng.standard_normal((OC, C, K)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv1"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)
    conv2 = helper.make_node("Conv", ["x", "w2"], ["conv2"], kernel_shape=[K],
                             strides=[1], pads=[pl, pl], group=1)
    addn = helper.make_node("Add", ["conv1", "conv2"], ["y"])
    p = save_model(os.path.join(tmp, "conv_add_conv.onnx"), [conv, conv2, addn],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, OC, Lseq])], {"w": w, "w2": w2})
    got = run(p, x)
    ref = ref_conv1d(x, w, None, stride=1, pads=(pl, pl)) + ref_conv1d(x, w2, None, stride=1, pads=(pl, pl))
    e = _maxerr(got, ref)
    _report("Conv1d+Conv1d (ncl1d+ncl1d)", e < ATOL, "err=%.6f" % e)

    # --- Stage B: Conv1d -> Sub(标量) ---
    conv_s = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                              strides=[1], pads=[pl, pl], group=1)
    sub = helper.make_node("Sub", ["conv", "s"], ["y"])
    p = save_model(os.path.join(tmp, "conv_sub_scalar.onnx"), [conv_s, sub],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, OC, Lseq])],
                   {"w": w, "s": np.float32(0.25)})
    got = run(p, x)
    ref = ref_conv1d(x, w, None, stride=1, pads=(pl, pl)) - 0.25
    e = _maxerr(got, ref)
    _report("Conv1d->Sub(scalar)", e < ATOL, "err=%.6f" % e)

    # --- Stage B: Conv1d -> Mul(标量) ---
    conv_m = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                              strides=[1], pads=[pl, pl], group=1)
    mul = helper.make_node("Mul", ["conv", "s"], ["y"])
    p = save_model(os.path.join(tmp, "conv_mul_scalar.onnx"), [conv_m, mul],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, OC, Lseq])],
                   {"w": w, "s": np.float32(2.0)})
    got = run(p, x)
    ref = ref_conv1d(x, w, None, stride=1, pads=(pl, pl)) * 2.0
    e = _maxerr(got, ref)
    _report("Conv1d->Mul(scalar)", e < ATOL, "err=%.6f" % e)


# ---------------------------------------------------------------- 负例 (fail-closed)
def negative_cases(tmp):
    rng = np.random.default_rng(99)

    # rank-5 输入 -> Relu：不支持的激活 rank
    N, C, Lseq = 1, 4, 5
    x5 = rng.standard_normal((N, C, 1, 1, Lseq)).astype(np.float32)
    relu = helper.make_node("Relu", ["x"], ["y"])
    p = save_model(os.path.join(tmp, "neg_rank5.onnx"), [relu],
                   [("x", TensorProto.FLOAT, [N, C, 1, 1, Lseq])],
                   [("y", TensorProto.FLOAT, [N, C, 1, 1, Lseq])], {})
    expect_err("Relu rank-5 fail-closed", lambda: run(p, x5), {"E_LOWERING", "E_SHAPE_INFER"})

    # f64 模型 -> 不支持 dtype
    x = rng.standard_normal((1, 4, 5)).astype(np.float64)
    relu = helper.make_node("Relu", ["x"], ["y"])
    p = save_model(os.path.join(tmp, "neg_f64.onnx"), [relu],
                   [("x", TensorProto.DOUBLE, [1, 4, 5])],
                   [("y", TensorProto.DOUBLE, [1, 4, 5])], {})
    expect_err("Relu f64 fail-closed", lambda: run(p, x.astype(np.float32)),
               {"E_DTYPE", "E_LOWERING", "E_SHAPE_INFER"})

    # ncl1d + 非标量常量广播 -> fail-closed（仅支持标量广播）
    N, C, Lseq, OC, K = 1, 5, 7, 6, 3
    x = rng.standard_normal((N, C, Lseq)).astype(np.float32)
    w = rng.standard_normal((OC, C, K)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[(K - 1) // 2, (K - 1) // 2], group=1)
    # 常量 shape [OC] 与 [N,OC,L] 不可广播到 NCL 逐点（channel 广播未实现）
    add = helper.make_node("Add", ["conv", "bias"], ["y"])
    p = save_model(os.path.join(tmp, "neg_add_chbroadcast.onnx"), [conv, add],
                   [("x", TensorProto.FLOAT, [N, C, Lseq])],
                   [("y", TensorProto.FLOAT, [N, OC, Lseq])],
                   {"w": w, "bias": rng.standard_normal((OC,)).astype(np.float32)})
    expect_err("Add ncl1d+channel-broadcast fail-closed", lambda: run(p, x),
               {"E_LOWERING", "E_SHAPE_INFER"})


def main():
    tmp = tempfile.mkdtemp(prefix="test_ncl1d_act_")
    try:
        print("== 正例：rank-3 NCL 逐点激活/元素级链 ==")
        positive_cases(tmp)
        print("== 负例：fail-closed ==")
        negative_cases(tmp)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n%d passed, %d failed" % (_PASS, _FAIL))
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())