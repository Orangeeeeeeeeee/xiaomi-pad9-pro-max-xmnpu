#!/usr/bin/env python3
"""P1 rank-3 NCL (1-D) Softmax axis=2（长度轴 L）主机 lowering 测试（Q17）。

覆盖 ONNX opset13 Softmax 在 rank-3 NCL [N,C,L]（Stage A ncl1d 契约，物理
NHWC [N,1,L,Cp]）上的 axis=2 (L) 语义：对每个 (N,C) 通道在 L 上做数值稳定
softmax。实现为 per-(n,c) copy2d 物化 + softmax_f16(rows=N*C, cols=L,
cp=align(L)) + copy2d 写回；纯 copy2d/softmax_f16，无新 kernel/ELF/plan ABI/
guard/preflight/默认行为。

双参考：独立 numpy fp32 + ONNX ReferenceEvaluator（onnx 1.24；纯 Conv/Softmax
链正常）。已知 onnx 1.24 ReferenceEvaluator 的 BatchNormalization 参考可能有
bug，故 BN 链仅用 numpy 参考（避开 BN ReferenceEvaluator）。

语义口径：
- axis 归一化（负轴 += rank）；NCL axis=2 (L) 与 axis=-1 等价；
- axis=1 (C) 走既有 softmax_f16(rows=N*L, cols=C, cp=Cp) 路径（不变）；
- axis=0 (N) fail-closed（E_LOWERING，无 strided-batch 归约原语）；越界 axis
  fail-closed（importer/IR axis 校验 E_ATTR_VALUE，或 lowering E_LOWERING），不静默错算；
- NLC（rank-3 linear 未 lift）保持旧语义 axis=2（末轴 C），不受本改动影响；
- rank-2 仅 axis=1；rank-4 NCHW/NHWC、rank-5 路径不变；
- padding：L padding 列（cpL-L）不被 softmax 读取（pack 仅 cols=L）；输出通道
  padding（Cp-C）零初始化且不被写回，保持全零。

运行：tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py
无设备、无 NPU、无 guard/preflight/ELF/内核库改动。
"""
import copy
import os
import sys
import tempfile
import warnings

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

# softmax_f16 展开的 f32 tile 运算在大幅值下会产生良性 RuntimeWarning（已验证
# 无 NaN、结果正确）；屏蔽以保持输出整洁，正例仍显式检查 NaN。
warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xmnpu_graph_compiler as GC
import xmnpu_lowering as LM
from xmnpu_onnx_importer import import_onnx
from xmnpu_ir import XmnpuError

ATOL = 2e-2          # f16 累加容差（与 conv1d/bn1d/act 测试一致口径）

_PASS = 0
_FAIL = 0
_MAXERR = [0.0]      # 全用例最大误差（f16 vs fp32 参考）


def _report(name, ok, detail=""):
    global _PASS, _FAIL
    if ok:
        _PASS += 1
        print("  PASS  %-54s %s" % (name, detail))
    else:
        _FAIL += 1
        print("  FAIL  %-54s %s" % (name, detail))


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


def run_lowered(model_path, feeds):
    """ONNX -> IR v2 -> P1 lowering -> legacy compile -> interpret；返回 (res, outs, env)。"""
    g = import_onnx(model_path, fold_constants=True, verify=True)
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
    return res, outs, env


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


def ref_softmax(x, axis):
    x = np.asarray(x, np.float32)
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def _maxerr(got, ref):
    return float(np.abs(np.asarray(got, np.float32) - np.asarray(ref, np.float32)).max())


def ref_eval(model_path, feeds):
    """ONNX ReferenceEvaluator fp32 参考（纯 Conv/Softmax 链；避开 BN）。"""
    m = onnx.load(model_path)
    ref = ReferenceEvaluator(m)
    return ref.run(None, {k: np.asarray(v, np.float32) for k, v in feeds.items()})[0]


# ---------------------------------------------------------------- 正例：形状覆盖
def positive_shapes(tmp):
    rng = np.random.default_rng(2024)
    # (N, OC, L)：OC=NCL 通道维（Cp 对齐/非对齐），L=长度轴；C_in=3, K=3, pl=1
    cases = [
        (1, 5, 1), (1, 5, 3), (1, 5, 7), (1, 5, 33),
        (1, 8, 3), (1, 16, 7), (1, 17, 3), (1, 17, 33),
        (2, 8, 1), (2, 8, 7), (2, 16, 3), (2, 17, 7),
    ]
    C_in, K = 3, 3
    pl = (K - 1) // 2
    for (N, OC, L) in cases:
        x = rng.standard_normal((N, C_in, L)).astype(np.float32)
        w = rng.standard_normal((OC, C_in, K)).astype(np.float32)
        conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                                strides=[1], pads=[pl, pl], group=1)
        sm = helper.make_node("Softmax", ["conv"], ["y"], axis=2)
        p = save_model(tmp, "a2_%d_%d_%d" % (N, OC, L), [conv, sm],
                       [("x", TensorProto.FLOAT, [N, C_in, L])],
                       [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
        got = run_lowered(p, {"x": x})[1]["y"]
        ref = ref_softmax(ref_conv1d(x, w, pads=(pl, pl)), 2)
        e = _maxerr(got, ref)
        _MAXERR[0] = max(_MAXERR[0], e)
        eref = ref_eval(p, {"x": x})          # 双参考：ReferenceEvaluator
        e2 = _maxerr(got, eref)
        _MAXERR[0] = max(_MAXERR[0], e2)
        ok = e < ATOL and e2 < ATOL and not np.isnan(got).any()
        Cp = LM._align(OC)
        _report("Conv1d->Softmax(a=2) N=%d C=%d L=%d Cp=%d" % (N, OC, L, Cp),
                ok, "err_np=%.6f err_ref=%.6f" % (e, e2))


# ---------------------------------------------------------------- 极端值/大值稳定
def extreme_values(tmp):
    rng = np.random.default_rng(7)
    # 大幅值 conv 输出（跨 ±千级，远超 f16 naive-exp 溢出阈），验证 max-shift 稳定
    N, C_in, OC, L, K = 1, 5, 6, 7, 3
    pl = (K - 1) // 2
    x = (rng.standard_normal((N, C_in, L)) * 10).astype(np.float32)
    w = (rng.standard_normal((OC, C_in, K)) * 10).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)
    sm = helper.make_node("Softmax", ["conv"], ["y"], axis=2)
    p = save_model(tmp, "a2_extreme", [conv, sm],
                   [("x", TensorProto.FLOAT, [N, C_in, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    got = run_lowered(p, {"x": x})[1]["y"]
    conv_out = ref_conv1d(x, w, pads=(pl, pl))
    ref = ref_softmax(conv_out, 2)
    e = _maxerr(got, ref)
    _MAXERR[0] = max(_MAXERR[0], e)
    no_nan = not np.isnan(got).any()
    rowsum = got.sum(axis=2)                  # 每 (n,c) 在 L 上和为 1
    sum_ok = float(np.abs(rowsum - 1.0).max()) < 5e-2
    _report("Softmax(a=2) extreme values stable (no NaN, sum=1)",
            no_nan and e < ATOL and sum_ok,
            "err=%.6f conv_range=[%.0f,%.0f] max|sum-1|=%.6f"
            % (e, conv_out.min(), conv_out.max(), float(np.abs(rowsum - 1.0).max())))


# ---------------------------------------------------------------- 链式：Relu / Add
def chains(tmp):
    rng = np.random.default_rng(11)
    N, C_in, OC, L, K = 2, 5, 8, 7, 3
    pl = (K - 1) // 2
    x = rng.standard_normal((N, C_in, L)).astype(np.float32)
    w = rng.standard_normal((OC, C_in, K)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)
    conv_out = ref_conv1d(x, w, pads=(pl, pl))

    # Conv1d -> Softmax(a=2) -> Relu（ncl1d 输出可被下游 1-D 算子消费）
    sm = helper.make_node("Softmax", ["conv"], ["sm"], axis=2)
    relu = helper.make_node("Relu", ["sm"], ["y"])
    p = save_model(tmp, "a2_relu", [conv, sm, relu],
                   [("x", TensorProto.FLOAT, [N, C_in, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    got = run_lowered(p, {"x": x})[1]["y"]
    ref = np.maximum(ref_softmax(conv_out, 2), 0.0)
    e = _maxerr(got, ref)
    _MAXERR[0] = max(_MAXERR[0], e)
    _report("Conv1d->Softmax(a=2)->Relu chain", e < ATOL, "err=%.6f" % e)

    # Conv1d -> Softmax(a=2) -> Add(标量)
    sm2 = helper.make_node("Softmax", ["conv"], ["sm"], axis=2)
    add = helper.make_node("Add", ["sm", "s"], ["y"])
    p = save_model(tmp, "a2_add", [conv, sm2, add],
                   [("x", TensorProto.FLOAT, [N, C_in, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])],
                   {"w": w, "s": np.float32(0.5)})
    got = run_lowered(p, {"x": x})[1]["y"]
    ref = ref_softmax(conv_out, 2) + 0.5
    e = _maxerr(got, ref)
    _MAXERR[0] = max(_MAXERR[0], e)
    _report("Conv1d->Softmax(a=2)->Add(scalar) chain", e < ATOL, "err=%.6f" % e)


# ---------------------------------------------------------------- BN1d -> Softmax(a=2)
# BN ReferenceEvaluator 参考已知有 bug，仅用 numpy 参考（避开 BN）。
def bn_chain(tmp):
    rng = np.random.default_rng(13)
    for (N, C, L) in [(1, 5, 7), (2, 8, 6)]:
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        scale = rng.standard_normal((C,)).astype(np.float32) + 1.0
        bias = rng.standard_normal((C,)).astype(np.float32)
        mean = rng.standard_normal((C,)).astype(np.float32)
        var = np.abs(rng.standard_normal((C,)).astype(np.float32)) + 0.5
        bn = helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["bn"],
                              epsilon=1e-5)
        sm = helper.make_node("Softmax", ["bn"], ["y"], axis=2)
        p = save_model(tmp, "a2_bn_%d_%d_%d" % (N, C, L), [bn, sm],
                       [("x", TensorProto.FLOAT, [N, C, L])],
                       [("y", TensorProto.FLOAT, [N, C, L])],
                       {"s": scale, "b": bias, "m": mean, "v": var})
        got = run_lowered(p, {"x": x})[1]["y"]
        ref = ref_softmax(ref_bn1d(x, scale, bias, mean, var), 2)
        e = _maxerr(got, ref)
        _MAXERR[0] = max(_MAXERR[0], e)
        _report("BN1d->Softmax(a=2) N=%d C=%d L=%d (numpy ref)" % (N, C, L),
                e < ATOL, "err=%.6f" % e)


# ---------------------------------------------------------------- axis=1 vs axis=2 区分
def axis_distinction(tmp):
    rng = np.random.default_rng(17)
    N, C_in, OC, L, K = 2, 5, 8, 7, 3
    pl = (K - 1) // 2
    x = rng.standard_normal((N, C_in, L)).astype(np.float32)
    w = rng.standard_normal((OC, C_in, K)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)
    conv_out = ref_conv1d(x, w, pads=(pl, pl))

    sm1 = helper.make_node("Softmax", ["conv"], ["y1"], axis=1)
    p1 = save_model(tmp, "a2_dist_a1", [conv, sm1],
                    [("x", TensorProto.FLOAT, [N, C_in, L])],
                    [("y1", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    got1 = run_lowered(p1, {"x": x})[1]["y1"]
    ref1 = ref_softmax(conv_out, 1)
    e1 = _maxerr(got1, ref1)

    sm2 = helper.make_node("Softmax", ["conv"], ["y2"], axis=2)
    p2 = save_model(tmp, "a2_dist_a2", [conv, sm2],
                    [("x", TensorProto.FLOAT, [N, C_in, L])],
                    [("y2", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    got2 = run_lowered(p2, {"x": x})[1]["y2"]
    ref2 = ref_softmax(conv_out, 2)
    e2 = _maxerr(got2, ref2)

    differ = float(np.abs(got1 - got2).max()) > 1e-3   # 两轴归一化方向不同
    _MAXERR[0] = max(_MAXERR[0], e1, e2)
    _report("Softmax(a=1) matches ref (C 轴)", e1 < ATOL, "err=%.6f" % e1)
    _report("Softmax(a=2) matches ref (L 轴)", e2 < ATOL, "err=%.6f" % e2)
    _report("Softmax(a=1) != Softmax(a=2) (distinct axes)", differ,
            "max|a1-a2|=%.6f" % float(np.abs(got1 - got2).max()))


# ---------------------------------------------------------------- 输出 IO 契约 + padding 全零
def io_contract(tmp):
    rng = np.random.default_rng(19)
    N, C_in, OC, L, K = 2, 5, 8, 7, 3
    pl = (K - 1) // 2
    Cp = LM._align(OC)
    x = rng.standard_normal((N, C_in, L)).astype(np.float32)
    w = rng.standard_normal((OC, C_in, K)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)
    sm = helper.make_node("Softmax", ["conv"], ["y"], axis=2)
    p = save_model(tmp, "a2_io", [conv, sm],
                   [("x", TensorProto.FLOAT, [N, C_in, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    res, outs, env = run_lowered(p, {"x": x})
    ent = res.io_layout["outputs"]["y"]
    ok_shape = ent["logical_shape"] == [N, OC, L]
    ok_layout = ent["logical_layout"] == "NCL"
    ok_phys = ent["physical_shape"] == [N, 1, L, Cp]
    ok_pad = ent["channel_pad"] == Cp and ent["channel_logical"] == OC
    _report("Softmax(a=2) output io_layout (NCL/NHWC)",
            ok_shape and ok_layout and ok_phys and ok_pad,
            "logical=%s layout=%s phys=%s Cp=%d" % (ent["logical_shape"],
            ent["logical_layout"], ent["physical_shape"], ent["channel_pad"]))

    # 输出通道 padding（Cp-C）全零：直接检查物理 buffer [N,1,L,Cp]
    raw = env[ent["buffer"]]
    phys = np.frombuffer(raw[:N * 1 * L * Cp * 2], dtype=np.float16).reshape(N, 1, L, Cp)
    pad_zero = bool((phys[:, 0, :, OC:] == 0).all())
    _report("Softmax(a=2) output channel padding all-zero", pad_zero,
            "Cp=%d C=%d pad=%d" % (Cp, OC, Cp - OC))
    _report("Softmax(a=2) stats softmax_ops==1", res.stats.get("softmax_ops") == 1,
            str(res.stats.get("softmax_ops")))


# ---------------------------------------------------------------- NLC 回归（旧语义不变）
def nlc_regression(tmp):
    rng = np.random.default_rng(23)
    # rank-3 NLC linear 输入 [N,L,C]（未 lift）-> Softmax(axis=2)=末轴 C：旧路径
    for (N, L, C) in [(1, 5, 8), (2, 7, 5), (1, 3, 16)]:
        x = rng.standard_normal((N, L, C)).astype(np.float32)
        sm = helper.make_node("Softmax", ["x"], ["y"], axis=2)
        p = save_model(tmp, "a2_nlc_%d_%d_%d" % (N, L, C), [sm],
                       [("x", TensorProto.FLOAT, [N, L, C])],
                       [("y", TensorProto.FLOAT, [N, L, C])], {})
        got = run_lowered(p, {"x": x})[1]["y"]
        ref = ref_softmax(x, 2)
        e = _maxerr(got, ref)
        _MAXERR[0] = max(_MAXERR[0], e)
        _report("NLC Softmax(a=2) unchanged N=%d L=%d C=%d" % (N, L, C),
                e < ATOL, "err=%.6f" % e)


# ---------------------------------------------------------------- 负例 (fail-closed)
def negative_cases(tmp):
    rng = np.random.default_rng(29)
    N, C_in, OC, L, K = 1, 5, 8, 7, 3
    pl = (K - 1) // 2
    x = rng.standard_normal((N, C_in, L)).astype(np.float32)
    w = rng.standard_normal((OC, C_in, K)).astype(np.float32)
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)

    # NCL axis=0 (N)：跨 batch 归约，无 strided-batch 原语 -> fail-closed
    sm0 = helper.make_node("Softmax", ["conv"], ["y"], axis=0)
    p = save_model(tmp, "a2_neg_axis0", [conv, sm0],
                   [("x", TensorProto.FLOAT, [N, C_in, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    expect_err("NCL Softmax axis=0 fail-closed", lambda: run_lowered(p, {"x": x}),
               {"E_LOWERING"})

    # NCL axis=3（越界）：fail-closed（importer/IR axis 校验 E_ATTR_VALUE，或 lowering E_LOWERING）
    sm3 = helper.make_node("Softmax", ["conv"], ["y"], axis=3)
    p = save_model(tmp, "a2_neg_axis3", [conv, sm3],
                   [("x", TensorProto.FLOAT, [N, C_in, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    expect_err("NCL Softmax axis=3 (out of range) fail-closed",
               lambda: run_lowered(p, {"x": x}), {"E_ATTR_VALUE", "E_LOWERING"})

    # NCL axis=-4（归一化后仍越界）：fail-closed（importer/IR axis 校验 E_ATTR_VALUE，或 lowering E_LOWERING）
    smn4 = helper.make_node("Softmax", ["conv"], ["y"], axis=-4)
    p = save_model(tmp, "a2_neg_axisneg4", [conv, smn4],
                   [("x", TensorProto.FLOAT, [N, C_in, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    expect_err("NCL Softmax axis=-4 fail-closed", lambda: run_lowered(p, {"x": x}),
               {"E_ATTR_VALUE", "E_LOWERING"})

    # NCL axis=-1（归一化到 2）：应成功（归一化正确性）
    smn1 = helper.make_node("Softmax", ["conv"], ["y"], axis=-1)
    p = save_model(tmp, "a2_neg_axisneg1", [conv, smn1],
                   [("x", TensorProto.FLOAT, [N, C_in, L])],
                   [("y", TensorProto.FLOAT, [N, OC, L])], {"w": w})
    got = run_lowered(p, {"x": x})[1]["y"]
    ref = ref_softmax(ref_conv1d(x, w, pads=(pl, pl)), 2)
    e = _maxerr(got, ref)
    _MAXERR[0] = max(_MAXERR[0], e)
    _report("NCL Softmax axis=-1->2 normalization", e < ATOL, "err=%.6f" % e)

    # rank-2 axis=0：仅末轴 -> fail-closed（旧行为）
    x2 = rng.standard_normal((4, 6)).astype(np.float32)
    sm_r2 = helper.make_node("Softmax", ["x"], ["y"], axis=0)
    p = save_model(tmp, "a2_neg_rank2_axis0", [sm_r2],
                   [("x", TensorProto.FLOAT, [4, 6])],
                   [("y", TensorProto.FLOAT, [4, 6])], {})
    expect_err("rank-2 Softmax axis=0 fail-closed", lambda: run_lowered(p, {"x": x2}),
               {"E_LOWERING"})

    # N*C 超限（>32768）：fail-closed（axis=2 物化节点数上限，不静默错算）
    # N=300, OC=120 -> rows=N*C=36000 > 32768；C_in=1, K=1, L=1 保持模型小
    xL = rng.standard_normal((300, 1, 1)).astype(np.float32)
    wL = rng.standard_normal((120, 1, 1)).astype(np.float32)
    convL = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[1],
                             strides=[1], group=1)
    smL = helper.make_node("Softmax", ["conv"], ["y"], axis=2)
    p = save_model(tmp, "a2_neg_rows_overflow", [convL, smL],
                   [("x", TensorProto.FLOAT, [300, 1, 1])],
                   [("y", TensorProto.FLOAT, [300, 120, 1])], {"w": wL})
    expect_err("NCL Softmax axis=2 N*C overflow fail-closed",
               lambda: run_lowered(p, {"x": xL}), {"E_LOWERING"})


def main():
    tmp = tempfile.mkdtemp(prefix="test_ncl1d_softmax_a2_")
    try:
        print("== 正例：rank-3 NCL Softmax axis=2 (L) 形状覆盖 ==")
        positive_shapes(tmp)
        print("== 极端值/大值稳定 ==")
        extreme_values(tmp)
        print("== 链式：Relu / Add ==")
        chains(tmp)
        print("== BN1d -> Softmax(a=2)（numpy 参考）==")
        bn_chain(tmp)
        print("== axis=1 vs axis=2 区分 ==")
        axis_distinction(tmp)
        print("== 输出 IO 契约 + padding 全零 ==")
        io_contract(tmp)
        print("== NLC 回归：旧语义不变 ==")
        nlc_regression(tmp)
        print("== 负例：fail-closed ==")
        negative_cases(tmp)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n%d passed, %d failed" % (_PASS, _FAIL))
    print("max error (all cases, f16 vs fp32 ref): %.6f" % _MAXERR[0])
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())