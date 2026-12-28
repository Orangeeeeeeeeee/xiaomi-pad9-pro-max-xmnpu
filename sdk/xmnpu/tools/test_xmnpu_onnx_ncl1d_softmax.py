#!/usr/bin/env python3
"""P1 rank-3 NCL (1-D) Softmax 主机 lowering 测试（Q4）。

覆盖 ONNX opset13 Softmax 在 rank-3 NCL [N,C,L]（Stage A ncl1d 契约，物理
NHWC [N,1,L,Cp]）上的 axis=1 (C) 语义：Conv1d/BN1d/GlobalAveragePool1d →
Softmax 链，独立 numpy fp32 参考 + GC interpret 对拍（f16 容差）。

语义口径（与 ONNX ReferenceEvaluator 一致）：
- axis 归一化（负轴 += rank）；NCL axis=1 (C) 走 softmax_f16(rows=N*L,
  cols=C, cp=Cp)——通道在每 (n,l) 行内连续，精确；
- NCL axis=2 (L)（Q17 新增）经 per-(n,c) copy2d 物化 + softmax_f16
  (rows=N*C, cols=L, cp=align(L)) + copy2d 写回，纯 copy2d/softmax_f16；
- axis=0 (N) 跨 batch 归约，物理 NHWC [N,1,L,Cp] 无 strided-batch 原语，
  fail-closed（E_LOWERING）；
- NLC（rank-3 linear，未 lift）保持旧行为：仅 axis=2 (C) 支持；
- rank-2 / rank-4 路径不变（由 test_xmnpu_lowering.py 回归覆盖）。

输出 IO：逻辑 NCL [N,C,L]、logical_layout=NCL、物理 [N,1,L,Cp]、ncl1d ready，
可被下游 1-D 算子与边界 IO 消费。

运行：tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_softmax.py
无设备、无 NPU、无 guard/preflight/ELF/内核库改动。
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

# f16 累加容差（与 conv1d/bn1d/act 测试一致口径）
ATOL = 2e-2

_PASS = 0
_FAIL = 0


def _report(name, ok, detail=""):
    global _PASS, _FAIL
    if ok:
        _PASS += 1
        print("  PASS  %-46s %s" % (name, detail))
    else:
        _FAIL += 1
        print("  FAIL  %-46s %s" % (name, detail))


def save_model(tmp, name, nodes, inputs, outputs, inits, opset=13):
    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(a), name=nm) for nm, a in inits.items()])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    path = os.path.join(tmp, name + ".onnx")
    onnx.save(m, path)
    return path


def run_lowered(model_path, feeds, **imp_kw):
    """ONNX -> IR v2 -> P1 lowering -> legacy compile -> interpret（真实输入）。"""
    g = import_onnx(model_path, fold_constants=imp_kw.pop("fold_constants", True),
                    verify=True, **imp_kw)
    res = LM.lower_graph(g, precision="f16")
    ir = copy.deepcopy(res.legacy_ir)
    for name, arr in feeds.items():
        ent = res.io_layout["inputs"][name]
        raw = LM.pack_input(ent, np.asarray(arr)).tobytes()
        hit = [it for it in ir["inputs"] if it["name"] == ent["buffer"]]
        assert len(hit) == 1, (name, ent)
        hit[0]["init"] = "hex:" + raw.hex()
        hit[0]["bytes"] = len(raw)
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    outs = {}
    for name, ent in res.io_layout["outputs"].items():
        outs[name] = LM.unpack_output(ent, env[ent["buffer"]])
    return res, outs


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
def ref_conv1d(x, w, b=None, stride=1, pads=(0, 0)):
    x = np.asarray(x, np.float32)
    w = np.asarray(w, np.float32)
    N, C, Lx = x.shape
    OC, Cg, K = w.shape
    pl, pr = pads
    xpad = np.pad(x, ((0, 0), (0, 0), (pl, pr)))
    OL = (Lx + pl + pr - K) // stride + 1
    y = np.zeros((N, OC, OL), dtype=np.float32)
    for n in range(N):
        for oc in range(OC):
            for ic in range(Cg):
                for k in range(K):
                    y[n, oc] += xpad[n, ic, k * stride:k * stride + OL * stride:stride] \
                        * w[oc, ic, k]
    if b is not None:
        y += np.asarray(b, np.float32).reshape(1, -1, 1)
    return y


def ref_bn1d(x, scale, bias, mean, var, eps=1e-5):
    x = np.asarray(x, np.float32)
    r = lambda a: np.asarray(a, np.float32).reshape(1, -1, 1)
    return (x - r(mean)) / np.sqrt(r(var) + eps) * r(scale) + r(bias)


def ref_gap1d(x):
    return np.asarray(x, np.float32).mean(axis=2, keepdims=True)  # [N,C,1]


def ref_softmax(x, axis):
    x = np.asarray(x, np.float32)
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def _maxerr(got, ref):
    return float(np.abs(np.asarray(got, np.float32) - np.asarray(ref, np.float32)).max())


# ---------------------------------------------------------------- 正例
def positive_cases(tmp):
    rng = np.random.default_rng(2024)

    # --- Conv1d -> Softmax(axis=1)：N=1/2、C=5/8/16（含 Cp==C 与 padding）、L=3/7 ---
    for (N, C, L, OC, K) in [(1, 5, 7, 6, 3), (2, 8, 6, 8, 3), (1, 16, 3, 16, 3),
                             (2, 5, 3, 7, 3), (1, 8, 7, 5, 3), (2, 16, 7, 12, 3)]:
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        w = rng.standard_normal((OC, C, K)).astype(np.float32)
        b = rng.standard_normal((OC,)).astype(np.float32)
        pl = (K - 1) // 2
        conv = helper.make_node("Conv", ["x", "w", "b"], ["conv"], kernel_shape=[K],
                                strides=[1], pads=[pl, pl], group=1)
        sm = helper.make_node("Softmax", ["conv"], ["y"], axis=1)
        p = save_model(tmp, "conv_sm_%d_%d_%d_%d" % (N, C, L, OC), [conv, sm],
                       [("x", TensorProto.FLOAT, [N, C, L])],
                       [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w, "b": b})
        got = run_lowered(p, {"x": x})[1]["y"]
        ref = ref_softmax(ref_conv1d(x, w, b, pads=(pl, pl)), 1)
        e = _maxerr(got, ref)
        _report("Conv1d->Softmax(a=1) N=%d C=%d L=%d OC=%d" % (N, C, L, OC),
                e < ATOL, "err=%.6f" % e)

    # --- BN1d -> Softmax(axis=1) ---
    for (N, C, L) in [(1, 5, 7), (2, 8, 6), (1, 16, 3)]:
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        scale = rng.standard_normal((C,)).astype(np.float32) + 1.0
        bias = rng.standard_normal((C,)).astype(np.float32)
        mean = rng.standard_normal((C,)).astype(np.float32)
        var = np.abs(rng.standard_normal((C,)).astype(np.float32)) + 0.5
        bn = helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["bn"],
                              epsilon=1e-5)
        sm = helper.make_node("Softmax", ["bn"], ["y"], axis=1)
        p = save_model(tmp, "bn_sm_%d_%d_%d" % (N, C, L), [bn, sm],
                       [("x", TensorProto.FLOAT, [N, C, L])],
                       [("y", TensorProto.FLOAT, [N, C, L])],
                       {"s": scale, "b": bias, "m": mean, "v": var})
        got = run_lowered(p, {"x": x})[1]["y"]
        ref = ref_softmax(ref_bn1d(x, scale, bias, mean, var), 1)
        e = _maxerr(got, ref)
        _report("BN1d->Softmax(a=1) N=%d C=%d L=%d" % (N, C, L), e < ATOL, "err=%.6f" % e)

    # --- GlobalAveragePool1d -> Softmax(axis=1)：L=1（rows=N，cols=C）---
    for (N, C, L) in [(1, 5, 7), (2, 8, 6)]:
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        gap = helper.make_node("GlobalAveragePool", ["x"], ["g"])
        sm = helper.make_node("Softmax", ["g"], ["y"], axis=1)
        p = save_model(tmp, "gap_sm_%d_%d_%d" % (N, C, L), [gap, sm],
                       [("x", TensorProto.FLOAT, [N, C, L])],
                       [("y", TensorProto.FLOAT, [N, C, 1])], {})
        got = run_lowered(p, {"x": x})[1]["y"]
        ref = ref_softmax(ref_gap1d(x), 1)
        e = _maxerr(got, ref)
        _report("GAP1d->Softmax(a=1) N=%d C=%d L=%d" % (N, C, L), e < ATOL, "err=%.6f" % e)

    # --- Conv1d -> Softmax -> Relu 链（输出 ncl1d 可被下游 1-D 算子消费）---
    N, C, L, OC, K = 1, 5, 7, 6, 3
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((OC, C, K)).astype(np.float32)
    pl = (K - 1) // 2
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)
    sm = helper.make_node("Softmax", ["conv"], ["sm"], axis=1)
    relu = helper.make_node("Relu", ["sm"], ["y"])
    p = save_model(tmp, "conv_sm_relu", [conv, sm, relu],
                   [("x", TensorProto.FLOAT, [N, C, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    got = run_lowered(p, {"x": x})[1]["y"]
    ref = np.maximum(ref_softmax(ref_conv1d(x, w, pads=(pl, pl)), 1), 0.0)
    e = _maxerr(got, ref)
    _report("Conv1d->Softmax->Relu chain", e < ATOL, "err=%.6f" % e)

    # --- Conv1d -> Softmax -> Add(标量) 链 ---
    sm2 = helper.make_node("Softmax", ["conv"], ["sm"], axis=1)
    add = helper.make_node("Add", ["sm", "s"], ["y"])
    p = save_model(tmp, "conv_sm_add", [conv, sm2, add],
                   [("x", TensorProto.FLOAT, [N, C, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])],
                   {"w": w, "s": np.float32(0.5)})
    got = run_lowered(p, {"x": x})[1]["y"]
    ref = ref_softmax(ref_conv1d(x, w, pads=(pl, pl)), 1) + 0.5
    e = _maxerr(got, ref)
    _report("Conv1d->Softmax->Add(scalar) chain", e < ATOL, "err=%.6f" % e)

    # --- 行内 softmax 和为 1（数值性质）---
    N, C, L = 2, 8, 5
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((C, C, 3)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[3],
                            strides=[1], pads=[1, 1], group=1)
    sm = helper.make_node("Softmax", ["conv"], ["y"], axis=1)
    p = save_model(tmp, "conv_sm_sum1", [conv, sm],
                   [("x", TensorProto.FLOAT, [N, C, L])],
                   [("y", TensorProto.FLOAT, [N, C, L])], {"w": w})
    got = run_lowered(p, {"x": x})[1]["y"]
    rowsum = got.sum(axis=1)  # [N,L]
    _report("Softmax rows sum to 1 (f16)", float(np.abs(rowsum - 1.0).max()) < 5e-2,
            "max|sum-1|=%.6f" % float(np.abs(rowsum - 1.0).max()))

    # --- Conv1d -> Softmax(axis=2)：Q17 新增，L 轴归约（per-(n,c) 物化）---
    N, C, L, OC, K = 2, 8, 6, 8, 3
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((OC, C, K)).astype(np.float32)
    pl = (K - 1) // 2
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)
    sm = helper.make_node("Softmax", ["conv"], ["y"], axis=2)
    p = save_model(tmp, "conv_sm_a2", [conv, sm],
                   [("x", TensorProto.FLOAT, [N, C, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    got = run_lowered(p, {"x": x})[1]["y"]
    ref = ref_softmax(ref_conv1d(x, w, pads=(pl, pl)), 2)
    e = _maxerr(got, ref)
    _report("Conv1d->Softmax(a=2) N=%d C=%d L=%d OC=%d" % (N, C, L, OC),
            e < ATOL, "err=%.6f" % e)


# ---------------------------------------------------------------- NLC 回归（旧行为不变）
def nlc_regression(tmp):
    rng = np.random.default_rng(77)

    # rank-3 NLC linear 输入 [N,L,C] -> Softmax(axis=2)：旧路径，保持不变
    for (N, L, C) in [(1, 5, 8), (2, 7, 5), (1, 3, 16)]:
        x = rng.standard_normal((N, L, C)).astype(np.float32)
        sm = helper.make_node("Softmax", ["x"], ["y"], axis=2)
        p = save_model(tmp, "nlc_sm_%d_%d_%d" % (N, L, C), [sm],
                       [("x", TensorProto.FLOAT, [N, L, C])],
                       [("y", TensorProto.FLOAT, [N, L, C])], {})
        got = run_lowered(p, {"x": x})[1]["y"]
        ref = ref_softmax(x, 2)
        e = _maxerr(got, ref)
        _report("NLC Softmax(a=2) regression N=%d L=%d C=%d" % (N, L, C),
                e < ATOL, "err=%.6f" % e)

    # NLC 负轴 axis=-1（归一化到 2）：旧路径
    N, L, C = 1, 5, 8
    x = rng.standard_normal((N, L, C)).astype(np.float32)
    sm = helper.make_node("Softmax", ["x"], ["y"], axis=-1)
    p = save_model(tmp, "nlc_sm_negaxis", [sm],
                   [("x", TensorProto.FLOAT, [N, L, C])],
                   [("y", TensorProto.FLOAT, [N, L, C])], {})
    got = run_lowered(p, {"x": x})[1]["y"]
    ref = ref_softmax(x, 2)
    e = _maxerr(got, ref)
    _report("NLC Softmax(a=-1->2) regression", e < ATOL, "err=%.6f" % e)


# ---------------------------------------------------------------- 输出 IO 契约
def io_contract(tmp):
    rng = np.random.default_rng(5)
    N, C, L, OC, K = 2, 5, 7, 6, 3
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((OC, C, K)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[1, 1], group=1)
    sm = helper.make_node("Softmax", ["conv"], ["y"], axis=1)
    p = save_model(tmp, "sm_io", [conv, sm],
                   [("x", TensorProto.FLOAT, [N, C, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    res = run_lowered(p, {"x": x})[0]
    ent = res.io_layout["outputs"]["y"]
    ok_shape = ent["logical_shape"] == [N, OC, L]
    ok_layout = ent["logical_layout"] == "NCL"
    ok_phys = ent["physical_shape"] == [N, 1, L, ent["channel_pad"]]
    ok_pad = ent["channel_pad"] == LM._align(OC) and ent["channel_logical"] == OC
    ok_stats = res.stats.get("softmax_ops") == 1
    _report("Softmax NCL output io_layout (shape/layout/phys/pad)",
            ok_shape and ok_layout and ok_phys and ok_pad,
            "logical=%s layout=%s phys=%s Cp=%d" % (ent["logical_shape"],
            ent["logical_layout"], ent["physical_shape"], ent["channel_pad"]))
    _report("Softmax NCL stats softmax_ops==1", ok_stats, str(res.stats.get("softmax_ops")))


# ---------------------------------------------------------------- 负例 (fail-closed)
def negative_cases(tmp):
    rng = np.random.default_rng(99)
    N, C, L, OC, K = 1, 5, 7, 6, 3
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((OC, C, K)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[1, 1], group=1)

    # NCL axis=0 (N)：跨 batch 归约，物理布局不支持 -> fail-closed
    sm0 = helper.make_node("Softmax", ["conv"], ["y"], axis=0)
    p = save_model(tmp, "neg_sm_axis0", [conv, sm0],
                   [("x", TensorProto.FLOAT, [N, C, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    expect_err("NCL Softmax axis=0 fail-closed", lambda: run_lowered(p, {"x": x}),
               {"E_LOWERING"})

    # NCL axis=-2（归一化到 1）：应走 axis=1 成功（归一化正确性）
    smn = helper.make_node("Softmax", ["conv"], ["y"], axis=-2)
    p = save_model(tmp, "neg_sm_axisneg2", [conv, smn],
                   [("x", TensorProto.FLOAT, [N, C, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    got = run_lowered(p, {"x": x})[1]["y"]
    ref = ref_softmax(ref_conv1d(x, w, pads=(1, 1)), 1)
    e = _maxerr(got, ref)
    _report("NCL Softmax axis=-2->1 normalization", e < ATOL, "err=%.6f" % e)

    # NLC axis=1：NLC 仅支持 axis=2 -> fail-closed（旧行为）
    N2, L2, C2 = 1, 5, 8
    xn = rng.standard_normal((N2, L2, C2)).astype(np.float32)
    smn1 = helper.make_node("Softmax", ["x"], ["y"], axis=1)
    p = save_model(tmp, "neg_nlc_sm_axis1", [smn1],
                   [("x", TensorProto.FLOAT, [N2, L2, C2])],
                   [("y", TensorProto.FLOAT, [N2, L2, C2])], {})
    expect_err("NLC Softmax axis=1 fail-closed", lambda: run_lowered(p, {"x": xn}),
               {"E_LOWERING"})

    # NLC axis=0：fail-closed（旧行为）
    smn0 = helper.make_node("Softmax", ["x"], ["y"], axis=0)
    p = save_model(tmp, "neg_nlc_sm_axis0", [smn0],
                   [("x", TensorProto.FLOAT, [N2, L2, C2])],
                   [("y", TensorProto.FLOAT, [N2, L2, C2])], {})
    expect_err("NLC Softmax axis=0 fail-closed", lambda: run_lowered(p, {"x": xn}),
               {"E_LOWERING"})


def main():
    tmp = tempfile.mkdtemp(prefix="test_ncl1d_softmax_")
    try:
        print("== 正例：rank-3 NCL Softmax axis=1 (C) ==")
        positive_cases(tmp)
        print("== NLC 回归：rank-3 linear axis=2 旧行为 ==")
        nlc_regression(tmp)
        print("== 输出 IO 契约 ==")
        io_contract(tmp)
        print("== 负例：fail-closed ==")
        negative_cases(tmp)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n%d passed, %d failed" % (_PASS, _FAIL))
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
