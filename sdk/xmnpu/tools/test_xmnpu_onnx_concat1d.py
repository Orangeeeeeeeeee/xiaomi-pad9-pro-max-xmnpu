#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 rank-3 NCL [N,C,L] f16 Concat 主机 lowering 测试（仅主机 / interpret 对拍）。

覆盖：
  * axis 0/1/2 与负 axis（-1/-2/-3 归一化），N=1/2，C 对齐/非对齐/跨 16 边界，
    L 奇偶，2/3 输入，不同 C_i，单输入（拷贝语义）。
  * 上游 Conv1d/MaxPool1d/AveragePool1d/GlobalAveragePool1d/BN1d/Relu 与下游
    Conv1d/Relu/MaxPool1d/BN1d 链中的可行组合。
  * fail-closed 异常：NCL/NLC 混用、维度不匹配、axis 越界、rank-5、零尺寸。
  * rank-3 NLC Concat 既有行为保持不变（正例回归）。

参考实现为独立 numpy fp32；对拍经 xmnpu_lowering.lower_graph + xmnpu_graph_compiler
compile_graph/interpret（f16 物理 NHWC [N,1,L,Cp]）。纯 Concat 为逐元素拷贝（无算术），
使用 f16 可精确表示的整数输入使最大误差为 0；链式算子含 f16 算术，容差 ATOL_CHAIN。

仅主机、不触设备、无新 ELF/kernel/runtime/plan ABI、不改 guard/preflight/阈值。
"""
import copy
import os
import shutil
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import xmnpu_graph_compiler as GC          # noqa: E402
import xmnpu_lowering as LM                # noqa: E402
from xmnpu_ir import XmnpuError            # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

# 纯 Concat（f16 精确整数输入）：逐元素拷贝，理论最大误差 0；留极小裕量。
ATOL_EXACT = 1e-6
# 链式算子（Conv/Pool/BN 含 f16 算术）：与 ncl1d_act 同口径。
ATOL_CHAIN = 2e-2

_report = []
_PASS = 0
_FAIL = 0
_MAX_ERR = {"exact": 0.0, "chain": 0.0}


def check(name, cond, detail=""):
    global _PASS, _FAIL
    ok = bool(cond)
    _report.append((name, ok, detail))
    if ok:
        _PASS += 1
    else:
        _FAIL += 1
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))


def save_model(tmp, name, nodes, inputs, outputs, inits, opset=13):
    graph = helper.make_graph(nodes, name, inputs, outputs,
                              [numpy_helper.from_array(np.asarray(v), k) for k, v in inits.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path = os.path.join(tmp, name + ".onnx")
    onnx.save(model, path)
    return path


def run_model(tmp, name, nodes, inputs, outputs, inits, feeds, out_name, opset=13):
    """Lower + interpret + unpack；返回 fp32 逻辑输出（NCL/NCHW/...按 io_entry）。"""
    mp = save_model(tmp, name, nodes, inputs, outputs, inits, opset=opset)
    g = import_onnx(mp, fold_constants=True, verify=True)
    res = LM.lower_graph(g, precision="f16")
    ir = copy.deepcopy(res.legacy_ir)
    for fname, arr in feeds.items():
        ent = res.io_layout["inputs"][fname]
        raw = LM.pack_input(ent, np.asarray(arr)).tobytes()
        hits = [it for it in ir["inputs"] if it["name"] == ent["buffer"]]
        assert len(hits) == 1, (fname, hits)
        hits[0]["init"] = "hex:" + raw.hex()
        hits[0]["bytes"] = len(raw)
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    oent = res.io_layout["outputs"][out_name]
    return LM.unpack_output(oent, env[oent["buffer"]]), res


def expect_err(name, fn, codes):
    try:
        fn()
    except XmnpuError as exc:
        ok = exc.code in codes
        check(name, ok, "code=%s msg=%s" % (exc.code, str(exc)[:90]))
        return
    except Exception as exc:  # noqa: BLE001
        check(name, False, "unexpected %s: %s" % (type(exc).__name__, str(exc)[:90]))
        return
    check(name, False, "no exception raised")


def maxabs(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


# ------------------------------------------------------------------ 参考实现
def ref_concat(arrs, axis):
    return np.concatenate(arrs, axis=axis)


def ref_conv1d(x, w, b, stride=1, dilation=1, pads=(0, 0), group=1):
    """x [N,Ci,L], w [Co,Ci/g,K] -> [N,Co,OL] fp32。"""
    N, Ci, L = x.shape
    Co, Cig, K = w.shape
    pl, pr = pads
    xp = np.pad(x, ((0, 0), (0, 0), (pl, pr)), mode="constant")
    OL = (xp.shape[2] - (K - 1) * dilation - 1) // stride + 1
    out = np.zeros((N, Co, OL), dtype=np.float32)
    for n in range(N):
        for oc in range(Co):
            g = oc // (Cig)
            for ol in range(OL):
                acc = 0.0
                for ic in range(g * Cig, (g + 1) * Cig):
                    for k in range(K):
                        acc += xp[n, ic, ol * stride + k * dilation] * w[oc, ic - g * Cig, k]
                out[n, oc, ol] = acc
    out += b.reshape(1, Co, 1)
    return out


def ref_maxpool1d(x, k, stride=1, pads=(0, 0)):
    N, C, L = x.shape
    pl, pr = pads
    xp = np.pad(x, ((0, 0), (0, 0), (pl, pr)), mode="constant", constant_values=-np.inf)
    OL = (xp.shape[2] - k) // stride + 1
    out = np.full((N, C, OL), -np.inf, dtype=np.float32)
    for ol in range(OL):
        win = xp[:, :, ol * stride: ol * stride + k]
        out[:, :, ol] = win.max(axis=2)
    return out


def ref_avgpool1d(x, k, stride=1, pads=(0, 0), count_include_pad=False):
    N, C, L = x.shape
    pl, pr = pads
    xp = np.pad(x, ((0, 0), (0, 0), (pl, pr)), mode="constant")
    OL = (xp.shape[2] - k) // stride + 1
    out = np.zeros((N, C, OL), dtype=np.float32)
    for ol in range(OL):
        win = xp[:, :, ol * stride: ol * stride + k]
        if count_include_pad:
            out[:, :, ol] = win.mean(axis=2)
        else:
            cnt = 0
            tot = np.zeros((N, C), dtype=np.float32)
            for j in range(k):
                pos = ol * stride + j
                if pl <= pos < pl + L:
                    tot += xp[:, :, pos]
                    cnt += 1
            out[:, :, ol] = tot / max(cnt, 1)
    return out


def ref_gap1d(x):
    return x.mean(axis=2, keepdims=True)


def ref_bn1d(x, scale, bias, mean, var, eps=1e-5):
    return (x - mean.reshape(1, -1, 1)) / np.sqrt(var.reshape(1, -1, 1) + eps) * scale.reshape(1, -1, 1) \
        + bias.reshape(1, -1, 1)


def ref_relu(x):
    return np.maximum(x, 0.0)


def vi(name, shape, dtype=TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, dtype, list(shape))


def ncl_inputs(*shapes):
    return [vi("x%d" % i, s) for i, s in enumerate(shapes)]


def pool_identity(tmp, tag, xname, shape):
    """MaxPool k=1 stride=1 -> 恒等 NCL 生产者（ncl1d lifted）。"""
    nodes = [helper.make_node("MaxPool", [xname], [tag], kernel_shape=[1], strides=[1])]
    return nodes, tag


# ==================================================================== 主测试
def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_concat1d_")
    rng = np.random.default_rng(1234)
    try:
        # ---------------------------------------------------------- 纯 Concat
        # 用 f16 可精确表示的整数输入，使纯拷贝最大误差为 0。
        def exact_arr(shape, seed_off):
            r = np.random.default_rng(1000 + seed_off)
            a = r.integers(-8, 9, size=shape).astype(np.float32)
            return a

        # axis 1 (C)：对齐 / 非对齐 / 跨 16 边界 / 不同 C_i / 2、3 输入
        for tag, cshapes, axis in [
                ("c_axis1_aligned", [(1, 4, 5), (1, 4, 5)], 1),        # C'=8 (对齐)
                ("c_axis1_nonaligned", [(1, 5, 5), (1, 3, 5)], 1),     # C'=8
                ("c_axis1_cross16", [(1, 10, 5), (1, 10, 5)], 1),      # C'=20 跨 Cp=16 边界
                ("c_axis1_cross16b", [(1, 12, 5), (1, 12, 5)], 1),     # C'=24 跨边界
                ("c_axis1_exact32", [(1, 16, 5), (1, 16, 5)], 1),      # C'=32 恰为 Cp
                ("c_axis1_diff3", [(1, 4, 5), (1, 3, 5), (1, 5, 5)], 1),  # 3 输入不同 C_i
                ("c_axis1_n2", [(2, 4, 5), (2, 3, 5)], 1),             # N=2
        ]:
            xs = [exact_arr(s, i) for i, s in enumerate(cshapes)]
            nodes, feeds = [], {}
            outs = []
            for i, s in enumerate(cshapes):
                pn = "p%d" % i
                nodes.append(helper.make_node("MaxPool", ["x%d" % i], [pn],
                                              kernel_shape=[1], strides=[1]))
                feeds["x%d" % i] = xs[i]
                outs.append(pn)
            Co = sum(s[1] for s in cshapes)
            L = cshapes[0][2]
            N = cshapes[0][0]
            nodes.append(helper.make_node("Concat", outs, ["y"], axis=axis))
            out, _res = run_model(tmp, tag, nodes,
                                  [vi("x%d" % i, s) for i, s in enumerate(cshapes)],
                                  [vi("y", (N, Co, L))], {}, feeds, "y")
            ref = ref_concat(xs, axis)
            err = maxabs(out, ref)
            _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
            check(tag, out.shape == ref.shape and err <= ATOL_EXACT,
                  "shape=%s err=%.6g" % (list(out.shape), err))

        # axis 0 (N)：N=1+1、2+1、1+2
        for tag, nshapes in [
                ("n_axis0_1_1", [(1, 4, 5), (1, 4, 5)]),
                ("n_axis0_2_1", [(2, 4, 5), (1, 4, 5)]),
                ("n_axis0_1_2", [(1, 4, 5), (2, 4, 5)]),
        ]:
            xs = [exact_arr(s, i) for i, s in enumerate(nshapes)]
            nodes, feeds, outs = [], {}, []
            for i, s in enumerate(nshapes):
                pn = "p%d" % i
                nodes.append(helper.make_node("MaxPool", ["x%d" % i], [pn],
                                              kernel_shape=[1], strides=[1]))
                feeds["x%d" % i] = xs[i]
                outs.append(pn)
            No = sum(s[0] for s in nshapes)
            C, L = nshapes[0][1], nshapes[0][2]
            nodes.append(helper.make_node("Concat", outs, ["y"], axis=0))
            out, _res = run_model(tmp, tag, nodes,
                                  [vi("x%d" % i, s) for i, s in enumerate(nshapes)],
                                  [vi("y", (No, C, L))], {}, feeds, "y")
            ref = ref_concat(xs, 0)
            err = maxabs(out, ref)
            _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
            check(tag, out.shape == ref.shape and err <= ATOL_EXACT,
                  "shape=%s err=%.6g" % (list(out.shape), err))

        # axis 2 (L)：奇偶 L、N=1/2
        for tag, lshapes in [
                ("l_axis2_odd", [(1, 4, 3), (1, 4, 4)]),     # L'=7 奇
                ("l_axis2_even", [(1, 4, 4), (1, 4, 4)]),    # L'=8 偶
                ("l_axis2_n2", [(2, 4, 5), (2, 4, 3)]),      # N=2, L'=8
        ]:
            xs = [exact_arr(s, i) for i, s in enumerate(lshapes)]
            nodes, feeds, outs = [], {}, []
            for i, s in enumerate(lshapes):
                pn = "p%d" % i
                nodes.append(helper.make_node("MaxPool", ["x%d" % i], [pn],
                                              kernel_shape=[1], strides=[1]))
                feeds["x%d" % i] = xs[i]
                outs.append(pn)
            N, C = lshapes[0][0], lshapes[0][1]
            Lo = sum(s[2] for s in lshapes)
            nodes.append(helper.make_node("Concat", outs, ["y"], axis=2))
            out, _res = run_model(tmp, tag, nodes,
                                  [vi("x%d" % i, s) for i, s in enumerate(lshapes)],
                                  [vi("y", (N, C, Lo))], {}, feeds, "y")
            ref = ref_concat(xs, 2)
            err = maxabs(out, ref)
            _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
            check(tag, out.shape == ref.shape and err <= ATOL_EXACT,
                  "shape=%s err=%.6g" % (list(out.shape), err))

        # 负 axis：-1(=2)、-2(=1)、-3(=0)
        for tag, neg, cshapes in [
                ("neg_axis_m1", -1, [(1, 4, 5), (1, 4, 3)]),   # =axis2 (L)，N/C 同
                ("neg_axis_m2", -2, [(1, 4, 5), (1, 3, 5)]),   # =axis1 (C)，N/L 同
                ("neg_axis_m3", -3, [(1, 4, 5), (1, 4, 5)]),   # =axis0 (N)，C/L 同
        ]:
            xs = [exact_arr(s, i) for i, s in enumerate(cshapes)]
            nodes, feeds, outs = [], {}, []
            for i, s in enumerate(cshapes):
                pn = "p%d" % i
                nodes.append(helper.make_node("MaxPool", ["x%d" % i], [pn],
                                              kernel_shape=[1], strides=[1]))
                feeds["x%d" % i] = xs[i]
                outs.append(pn)
            if neg == -1:
                oshape = (cshapes[0][0], cshapes[0][1], sum(s[2] for s in cshapes))
                refaxis = 2
            elif neg == -2:
                oshape = (cshapes[0][0], sum(s[1] for s in cshapes), cshapes[0][2])
                refaxis = 1
            else:
                oshape = (sum(s[0] for s in cshapes), cshapes[0][1], cshapes[0][2])
                refaxis = 0
            nodes.append(helper.make_node("Concat", outs, ["y"], axis=neg))
            out, _res = run_model(tmp, tag, nodes,
                                  [vi("x%d" % i, s) for i, s in enumerate(cshapes)],
                                  [vi("y", oshape)], {}, feeds, "y")
            ref = ref_concat(xs, refaxis)
            err = maxabs(out, ref)
            _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
            check(tag, out.shape == ref.shape and err <= ATOL_EXACT,
                  "shape=%s err=%.6g" % (list(out.shape), err))

        # 单输入 Concat（拷贝语义，输出=输入，新 buffer）
        x1 = exact_arr((1, 4, 5), 0)
        nodes = [helper.make_node("MaxPool", ["x0"], ["p0"], kernel_shape=[1], strides=[1]),
                 helper.make_node("Concat", ["p0"], ["y"], axis=1)]
        out, _res = run_model(tmp, "single_input", nodes, [vi("x0", (1, 4, 5))],
                              [vi("y", (1, 4, 5))], {}, {"x0": x1}, "y")
        err = maxabs(out, x1)
        _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
        check("single_input_copy", out.shape == (1, 4, 5) and err <= ATOL_EXACT,
              "err=%.6g" % err)

        # 大 L + 非对齐 C（axis=1）：验证输出 buffer 按 N*1*L*Cp 完整定尺
        # （_finish out_bytes 对 ncl1d rank-3 用 shape[2]=L）。
        xL1 = exact_arr((1, 3, 200), 0)
        xL2 = exact_arr((1, 2, 200), 1)
        nodes = [helper.make_node("MaxPool", ["x0"], ["p0"], kernel_shape=[1], strides=[1]),
                 helper.make_node("MaxPool", ["x1"], ["p1"], kernel_shape=[1], strides=[1]),
                 helper.make_node("Concat", ["p0", "p1"], ["y"], axis=1)]
        out, _res = run_model(tmp, "c_axis1_bigL", nodes,
                              [vi("x0", (1, 3, 200)), vi("x1", (1, 2, 200))],
                              [vi("y", (1, 5, 200))], {}, {"x0": xL1, "x1": xL2}, "y")
        ref = np.concatenate([xL1, xL2], axis=1)
        err = maxabs(out, ref)
        _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
        check("c_axis1_bigL_nonaligned", out.shape == (1, 5, 200) and err <= ATOL_EXACT,
              "shape=%s err=%.6g" % (list(out.shape), err))

        # ---------------------------------------------------------- 链式算子
        # 上游 Conv1d -> Concat -> 下游 Conv1d
        # x [1,4,8] -> Conv1d(k=3,s=1,p=1, 4->4) -> c1 [1,4,8]
        # x -> Conv1d(k=1,s=1, 4->2) -> c2 [1,2,8]
        # Concat(c1,c2,axis=1) -> [1,6,8] -> Conv1d(k=1, 6->3) -> out [1,3,8]
        x = rng.standard_normal((1, 4, 8)).astype(np.float32)
        w1 = rng.standard_normal((4, 4, 3)).astype(np.float32) * 0.3
        b1 = np.zeros((4,), dtype=np.float32)
        w2 = rng.standard_normal((2, 4, 1)).astype(np.float32) * 0.3
        b2 = np.zeros((2,), dtype=np.float32)
        w3 = rng.standard_normal((3, 6, 1)).astype(np.float32) * 0.3
        b3 = np.zeros((3,), dtype=np.float32)
        nodes = [
            helper.make_node("Conv", ["x", "w1", "b1"], ["c1"], kernel_shape=[3],
                             strides=[1], pads=[1, 1]),
            helper.make_node("Conv", ["x", "w2", "b2"], ["c2"], kernel_shape=[1],
                             strides=[1]),
            helper.make_node("Concat", ["c1", "c2"], ["cat"], axis=1),
            helper.make_node("Conv", ["cat", "w3", "b3"], ["y"], kernel_shape=[1],
                             strides=[1]),
        ]
        inits = {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3}
        out, _res = run_model(tmp, "chain_conv_cat_conv", nodes, [vi("x", (1, 4, 8))],
                              [vi("y", (1, 3, 8))], inits, {"x": x}, "y")
        c1 = ref_conv1d(x, w1, b1, stride=1, dilation=1, pads=(1, 1))
        c2 = ref_conv1d(x, w2, b2, stride=1, dilation=1, pads=(0, 0))
        cat = np.concatenate([c1, c2], axis=1)
        ref = ref_conv1d(cat, w3, b3, stride=1, dilation=1, pads=(0, 0))
        err = maxabs(out, ref)
        _MAX_ERR["chain"] = max(_MAX_ERR["chain"], err)
        check("chain_conv_cat_conv", out.shape == ref.shape and err <= ATOL_CHAIN,
              "shape=%s err=%.6g" % (list(out.shape), err))

        # 上游 Conv1d -> Concat -> 下游 Relu
        x = rng.standard_normal((2, 4, 6)).astype(np.float32)
        w1 = rng.standard_normal((4, 4, 3)).astype(np.float32) * 0.3
        b1 = np.zeros((4,), dtype=np.float32)
        w2 = rng.standard_normal((3, 4, 1)).astype(np.float32) * 0.3
        b2 = np.zeros((3,), dtype=np.float32)
        nodes = [
            helper.make_node("Conv", ["x", "w1", "b1"], ["c1"], kernel_shape=[3],
                             strides=[1], pads=[1, 1]),
            helper.make_node("Conv", ["x", "w2", "b2"], ["c2"], kernel_shape=[1],
                             strides=[1]),
            helper.make_node("Concat", ["c1", "c2"], ["cat"], axis=1),
            helper.make_node("Relu", ["cat"], ["y"]),
        ]
        inits = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}
        out, _res = run_model(tmp, "chain_conv_cat_relu", nodes, [vi("x", (2, 4, 6))],
                              [vi("y", (2, 7, 6))], inits, {"x": x}, "y")
        c1 = ref_conv1d(x, w1, b1, stride=1, dilation=1, pads=(1, 1))
        c2 = ref_conv1d(x, w2, b2, stride=1, dilation=1, pads=(0, 0))
        ref = ref_relu(np.concatenate([c1, c2], axis=1))
        err = maxabs(out, ref)
        _MAX_ERR["chain"] = max(_MAX_ERR["chain"], err)
        check("chain_conv_cat_relu", out.shape == ref.shape and err <= ATOL_CHAIN,
              "shape=%s err=%.6g" % (list(out.shape), err))

        # 上游 Conv1d -> Concat -> 下游 MaxPool1d
        x = rng.standard_normal((1, 4, 10)).astype(np.float32)
        w1 = rng.standard_normal((4, 4, 1)).astype(np.float32) * 0.3
        b1 = np.zeros((4,), dtype=np.float32)
        w2 = rng.standard_normal((2, 4, 1)).astype(np.float32) * 0.3
        b2 = np.zeros((2,), dtype=np.float32)
        nodes = [
            helper.make_node("Conv", ["x", "w1", "b1"], ["c1"], kernel_shape=[1], strides=[1]),
            helper.make_node("Conv", ["x", "w2", "b2"], ["c2"], kernel_shape=[1], strides=[1]),
            helper.make_node("Concat", ["c1", "c2"], ["cat"], axis=1),
            helper.make_node("MaxPool", ["cat"], ["y"], kernel_shape=[2], strides=[2]),
        ]
        inits = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}
        out, _res = run_model(tmp, "chain_conv_cat_maxpool", nodes, [vi("x", (1, 4, 10))],
                              [vi("y", (1, 6, 5))], inits, {"x": x}, "y")
        c1 = ref_conv1d(x, w1, b1, stride=1, dilation=1, pads=(0, 0))
        c2 = ref_conv1d(x, w2, b2, stride=1, dilation=1, pads=(0, 0))
        ref = ref_maxpool1d(np.concatenate([c1, c2], axis=1), 2, stride=2, pads=(0, 0))
        err = maxabs(out, ref)
        _MAX_ERR["chain"] = max(_MAX_ERR["chain"], err)
        check("chain_conv_cat_maxpool", out.shape == ref.shape and err <= ATOL_CHAIN,
              "shape=%s err=%.6g" % (list(out.shape), err))

        # 上游 BN1d -> Concat -> 下游 BN1d（两个独立输入，C=4 与 C=3）
        x0 = rng.standard_normal((1, 4, 6)).astype(np.float32)
        x1 = rng.standard_normal((1, 3, 6)).astype(np.float32)
        s1 = np.ones((4,), dtype=np.float32); b1 = np.zeros((4,), dtype=np.float32)
        m1 = np.zeros((4,), dtype=np.float32); v1 = np.ones((4,), dtype=np.float32)
        s2 = np.full((3,), 0.5, dtype=np.float32); b2 = np.full((3,), 0.1, dtype=np.float32)
        m2 = np.full((3,), 0.2, dtype=np.float32); v2 = np.full((3,), 0.8, dtype=np.float32)
        s3 = np.ones((7,), dtype=np.float32); b3 = np.zeros((7,), dtype=np.float32)
        m3 = np.zeros((7,), dtype=np.float32); v3 = np.ones((7,), dtype=np.float32)
        nodes = [
            helper.make_node("BatchNormalization", ["x0", "s1", "b1", "m1", "v1"], ["n1"]),
            helper.make_node("BatchNormalization", ["x1", "s2", "b2", "m2", "v2"], ["n2"]),
            helper.make_node("Concat", ["n1", "n2"], ["cat"], axis=1),
            helper.make_node("BatchNormalization", ["cat", "s3", "b3", "m3", "v3"], ["y"]),
        ]
        inits = {"s1": s1, "b1": b1, "m1": m1, "v1": v1, "s2": s2, "b2": b2,
                 "m2": m2, "v2": v2, "s3": s3, "b3": b3, "m3": m3, "v3": v3}
        out, _res = run_model(tmp, "chain_bn_cat_bn", nodes,
                              [vi("x0", (1, 4, 6)), vi("x1", (1, 3, 6))],
                              [vi("y", (1, 7, 6))], inits, {"x0": x0, "x1": x1}, "y")
        n1 = ref_bn1d(x0, s1, b1, m1, v1)
        n2 = ref_bn1d(x1, s2, b2, m2, v2)
        ref = ref_bn1d(np.concatenate([n1, n2], axis=1), s3, b3, m3, v3)
        err = maxabs(out, ref)
        _MAX_ERR["chain"] = max(_MAX_ERR["chain"], err)
        check("chain_bn_cat_bn", out.shape == ref.shape and err <= ATOL_CHAIN,
              "shape=%s err=%.6g" % (list(out.shape), err))

        # 上游 MaxPool1d -> Concat(axis=2, L) -> 下游 AveragePool1d
        x1 = rng.standard_normal((1, 4, 6)).astype(np.float32)
        x2 = rng.standard_normal((1, 4, 4)).astype(np.float32)
        nodes = [
            helper.make_node("MaxPool", ["x0"], ["p1"], kernel_shape=[2], strides=[1],
                             pads=[0, 0]),
            helper.make_node("MaxPool", ["x1"], ["p2"], kernel_shape=[2], strides=[1],
                             pads=[0, 0]),
            helper.make_node("Concat", ["p1", "p2"], ["cat"], axis=2),
            helper.make_node("AveragePool", ["cat"], ["y"], kernel_shape=[2], strides=[2]),
        ]
        out, _res = run_model(tmp, "chain_pool_cat_pool", nodes,
                              [vi("x0", (1, 4, 6)), vi("x1", (1, 4, 4))],
                              [vi("y", (1, 4, 4))], {}, {"x0": x1, "x1": x2}, "y")
        p1 = ref_maxpool1d(x1, 2, stride=1, pads=(0, 0))   # L=6 -> 5
        p2 = ref_maxpool1d(x2, 2, stride=1, pads=(0, 0))   # L=4 -> 3
        cat = np.concatenate([p1, p2], axis=2)             # L=8
        ref = ref_avgpool1d(cat, 2, stride=2, pads=(0, 0), count_include_pad=True)  # L=4
        err = maxabs(out, ref)
        _MAX_ERR["chain"] = max(_MAX_ERR["chain"], err)
        check("chain_pool_cat_pool", out.shape == ref.shape and err <= ATOL_CHAIN,
              "shape=%s err=%.6g" % (list(out.shape), err))

        # 上游 GAP1d -> Concat(axis=1, C)（GAP 输出 [N,C,1]）
        x1 = rng.standard_normal((1, 4, 8)).astype(np.float32)
        x2 = rng.standard_normal((1, 3, 8)).astype(np.float32)
        nodes = [
            helper.make_node("GlobalAveragePool", ["x0"], ["g1"]),
            helper.make_node("GlobalAveragePool", ["x1"], ["g2"]),
            helper.make_node("Concat", ["g1", "g2"], ["y"], axis=1),
        ]
        out, _res = run_model(tmp, "chain_gap_cat", nodes,
                              [vi("x0", (1, 4, 8)), vi("x1", (1, 3, 8))],
                              [vi("y", (1, 7, 1))], {}, {"x0": x1, "x1": x2}, "y")
        ref = np.concatenate([ref_gap1d(x1), ref_gap1d(x2)], axis=1)
        err = maxabs(out, ref)
        _MAX_ERR["chain"] = max(_MAX_ERR["chain"], err)
        check("chain_gap_cat", out.shape == ref.shape and err <= ATOL_CHAIN,
              "shape=%s err=%.6g" % (list(out.shape), err))

        # 上游 Relu -> Concat -> 下游 Relu（Activation 链）
        x1 = rng.standard_normal((1, 4, 5)).astype(np.float32)
        x2 = rng.standard_normal((1, 4, 5)).astype(np.float32)
        nodes = [
            helper.make_node("Relu", ["x0"], ["r1"]),
            helper.make_node("Relu", ["x1"], ["r2"]),
            helper.make_node("Concat", ["r1", "r2"], ["cat"], axis=1),
            helper.make_node("Relu", ["cat"], ["y"]),
        ]
        out, _res = run_model(tmp, "chain_relu_cat_relu", nodes,
                              [vi("x0", (1, 4, 5)), vi("x1", (1, 4, 5))],
                              [vi("y", (1, 8, 5))], {}, {"x0": x1, "x1": x2}, "y")
        ref = ref_relu(np.concatenate([ref_relu(x1), ref_relu(x2)], axis=1))
        err = maxabs(out, ref)
        _MAX_ERR["chain"] = max(_MAX_ERR["chain"], err)
        check("chain_relu_cat_relu", out.shape == ref.shape and err <= ATOL_CHAIN,
              "shape=%s err=%.6g" % (list(out.shape), err))

        # ---------------------------------------------------------- fail-closed
        # NCL/NLC 混用：x0->Conv1d(ncl1d)，x1 图输入(NLC) 直接进 Concat。
        def mixed_case():
            x0 = rng.standard_normal((1, 4, 5)).astype(np.float32)
            x1 = rng.standard_normal((1, 3, 5)).astype(np.float32)
            w = rng.standard_normal((4, 4, 1)).astype(np.float32) * 0.3
            b = np.zeros((4,), dtype=np.float32)
            nodes = [
                helper.make_node("Conv", ["x0", "w", "b"], ["c1"], kernel_shape=[1], strides=[1]),
                helper.make_node("Concat", ["c1", "x1"], ["y"], axis=1),
            ]
            inits = {"w": w, "b": b}
            run_model(tmp, "mixed_ncl_nlc", nodes,
                      [vi("x0", (1, 4, 5)), vi("x1", (1, 3, 5))],
                      [vi("y", (1, 7, 5))], inits, {"x0": x0, "x1": x1}, "y")
        expect_err("mixed_ncl_nlc_rejected", mixed_case, {"E_LOWERING", "E_SHAPE_INFER"})

        # 维度不匹配：axis=1 但两输入 N 不同（1 vs 2）。
        def dim_mismatch():
            x0 = rng.standard_normal((1, 4, 5)).astype(np.float32)
            x1 = rng.standard_normal((2, 3, 5)).astype(np.float32)
            nodes = [
                helper.make_node("MaxPool", ["x0"], ["p0"], kernel_shape=[1], strides=[1]),
                helper.make_node("MaxPool", ["x1"], ["p1"], kernel_shape=[1], strides=[1]),
                helper.make_node("Concat", ["p0", "p1"], ["y"], axis=1),
            ]
            run_model(tmp, "dim_mismatch", nodes,
                      [vi("x0", (1, 4, 5)), vi("x1", (2, 3, 5))],
                      [vi("y", (2, 7, 5))], {}, {"x0": x0, "x1": x1}, "y")
        expect_err("dim_mismatch_rejected", dim_mismatch,
                   {"E_SHAPE_INFER", "E_LOWERING", "E_GRAPH"})

        # axis 越界：rank-3 axis=3。
        def axis_oob():
            x0 = rng.standard_normal((1, 4, 5)).astype(np.float32)
            x1 = rng.standard_normal((1, 4, 5)).astype(np.float32)
            nodes = [
                helper.make_node("MaxPool", ["x0"], ["p0"], kernel_shape=[1], strides=[1]),
                helper.make_node("MaxPool", ["x1"], ["p1"], kernel_shape=[1], strides=[1]),
                helper.make_node("Concat", ["p0", "p1"], ["y"], axis=3),
            ]
            run_model(tmp, "axis_oob", nodes,
                      [vi("x0", (1, 4, 5)), vi("x1", (1, 4, 5))],
                      [vi("y", (1, 8, 5))], {}, {"x0": x0, "x1": x1}, "y")
        expect_err("axis_oob_rejected", axis_oob, {"E_ATTR_VALUE", "E_LOWERING"})

        # 负 axis 越界：axis=-4（rank-3 -> -1 < 0）。
        def neg_axis_oob():
            x0 = rng.standard_normal((1, 4, 5)).astype(np.float32)
            x1 = rng.standard_normal((1, 4, 5)).astype(np.float32)
            nodes = [
                helper.make_node("MaxPool", ["x0"], ["p0"], kernel_shape=[1], strides=[1]),
                helper.make_node("MaxPool", ["x1"], ["p1"], kernel_shape=[1], strides=[1]),
                helper.make_node("Concat", ["p0", "p1"], ["y"], axis=-4),
            ]
            run_model(tmp, "neg_axis_oob", nodes,
                      [vi("x0", (1, 4, 5)), vi("x1", (1, 4, 5))],
                      [vi("y", (1, 8, 5))], {}, {"x0": x0, "x1": x1}, "y")
        expect_err("neg_axis_oob_rejected", neg_axis_oob, {"E_ATTR_VALUE", "E_LOWERING"})

        # rank-5 Concat：rank 不支持。
        def rank5():
            x0 = rng.standard_normal((1, 4, 2, 5, 1)).astype(np.float32)
            x1 = rng.standard_normal((1, 4, 2, 5, 1)).astype(np.float32)
            nodes = [helper.make_node("Concat", ["x0", "x1"], ["y"], axis=1)]
            run_model(tmp, "rank5", nodes,
                      [vi("x0", (1, 4, 2, 5, 1)), vi("x1", (1, 4, 2, 5, 1))],
                      [vi("y", (1, 8, 2, 5, 1))], {}, {"x0": x0, "x1": x1}, "y")
        expect_err("rank5_rejected", rank5, {"E_LOWERING", "E_SHAPE_INFER", "E_GRAPH"})

        # ---------------------------------------------------------- NLC 回归
        # rank-3 NLC Concat（图输入直接 Concat，无 ncl1d）保持既有行为。
        a = rng.standard_normal((1, 2, 3)).astype(np.float32)
        b = rng.standard_normal((2, 2, 3)).astype(np.float32)
        nodes = [helper.make_node("Concat", ["a", "b"], ["y"], axis=0)]
        out, _res = run_model(tmp, "nlc_concat_axis0", nodes,
                              [vi("a", (1, 2, 3)), vi("b", (2, 2, 3))],
                              [vi("y", (3, 2, 3))], {}, {"a": a, "b": b}, "y")
        ref = np.concatenate([a, b], axis=0)
        err = maxabs(out, ref)
        check("nlc_concat_axis0_preserved", out.shape == ref.shape and err <= 1e-3,
              "shape=%s err=%.6g" % (list(out.shape), err))

        # rank-3 NLC Concat axis=2 (C)：NLC [N,L,C]，axis2=C，N/L 须同。
        a = rng.standard_normal((1, 4, 3)).astype(np.float32)
        b = rng.standard_normal((1, 4, 5)).astype(np.float32)
        nodes = [helper.make_node("Concat", ["a", "b"], ["y"], axis=2)]
        out, _res = run_model(tmp, "nlc_concat_axis2", nodes,
                              [vi("a", (1, 4, 3)), vi("b", (1, 4, 5))],
                              [vi("y", (1, 4, 8))], {}, {"a": a, "b": b}, "y")
        ref = np.concatenate([a, b], axis=2)
        err = maxabs(out, ref)
        check("nlc_concat_axis2_preserved", out.shape == ref.shape and err <= 1e-3,
              "shape=%s err=%.6g" % (list(out.shape), err))

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n==== concat1d 汇总 ====")
    print("PASS=%d FAIL=%d" % (_PASS, _FAIL))
    print("最大误差（纯 Concat，f16 精确整数输入）= %.6g" % _MAX_ERR["exact"])
    print("最大误差（链式算子，f16 算术）= %.6g" % _MAX_ERR["chain"])
    print("容差：ATOL_EXACT=%.0e, ATOL_CHAIN=%.0e" % (ATOL_EXACT, ATOL_CHAIN))
    return 1 if _FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())