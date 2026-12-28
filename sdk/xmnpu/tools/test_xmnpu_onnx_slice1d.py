#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 rank-3 NCL [N,C,L] f16 Slice 主机 lowering 测试（仅主机 / interpret 对拍）。

覆盖：
  * axes N(0)/C(1)/L(2) 与负 axis（-1/-2/-3 归一化），N=1/2，C 非 8 对齐（Cp padding），
    L 奇偶，负 start/end 索引，正向 step（N/L 轴 step>1）。
  * 上游 MaxPool k=1 恒等生产者（ncl1d lifted）与 Conv1d 生产者。
  * 下游 Relu/Concat/Pad/Conv1d 链与图输出 IO（logical_layout=NCL / physical=NHWC）。
  * fail-closed：C 轴 step>1、负 step、多轴 Slice、零尺寸输出、输出 shape 不匹配。

参考实现为独立 numpy fp32；对拍经 xmnpu_lowering.lower_graph + xmnpu_graph_compiler
compile_graph/interpret（f16 物理 NHWC [N,1,L,Cp]）。纯 Slice 为逐元素拷贝（无算术），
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

# 纯 Slice（f16 精确整数输入）：逐元素拷贝，理论最大误差 0；留极小裕量。
ATOL_EXACT = 1e-6
# 链式算子（Conv/Pool/BN 含 f16 算术）：与 ncl1d_act 同口径。
ATOL_CHAIN = 2e-2

_report = []
_PASS = 0
_FAIL = 0
_MAX_ERR = {"exact": 0.0, "chain": 0.0}
_SEED = [0]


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
    """Lower + interpret + unpack；返回 fp32 逻辑输出与 lowering 结果。"""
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


def exact_arr(shape, seed_off):
    """f16 可精确表示的小整数，纯拷贝误差为 0。"""
    r = np.random.default_rng(1000 + seed_off)
    return r.integers(-8, 9, size=shape).astype(np.float32)


# ------------------------------------------------------------------ 参考实现
def ref_slice(x, starts, ends, axes, steps):
    """ONNX Slice 语义（正 step，负索引归一化 + clamp）的 numpy 参考。"""
    res = x
    for i in range(len(starts)):
        ax = axes[i] + x.ndim if axes[i] < 0 else axes[i]
        dim = x.shape[ax]
        st, en, sp = starts[i], ends[i], steps[i]
        if st < 0:
            st += dim
        if en < 0:
            en += dim
        st = max(0, min(dim, st))
        en = max(0, min(dim, en))
        idx = np.arange(st, en, sp)
        res = np.take(res, idx, axis=ax)
    return res


def ref_conv1d(x, w, b, stride=1, dilation=1, pads=(0, 0)):
    """x [N,Ci,L], w [Co,Ci,K] -> [N,Co,OL] fp32（group=1）。"""
    N, Ci, L = x.shape
    Co, _, K = w.shape
    pl, pr = pads
    xp = np.pad(x, ((0, 0), (0, 0), (pl, pr)), mode="constant")
    OL = (xp.shape[2] - (K - 1) * dilation - 1) // stride + 1
    out = np.zeros((N, Co, OL), dtype=np.float32)
    for n in range(N):
        for oc in range(Co):
            for ol in range(OL):
                acc = 0.0
                for ic in range(Ci):
                    for k in range(K):
                        acc += xp[n, ic, ol * stride + k * dilation] * w[oc, ic, k]
                out[n, oc, ol] = acc
    out += b.reshape(1, Co, 1)
    return out


def ref_relu(x):
    return np.maximum(x, 0.0)


def ref_concat(arrs, axis):
    return np.concatenate(arrs, axis=axis)


def ref_pad_ncl(x, pads):
    # pads = [n0,c0,l0,n1,c1,l1]（NCL 顺序）
    n0, c0, l0, n1, c1, l1 = pads
    return np.pad(x, ((n0, n1), (c0, c1), (l0, l1)), mode="constant")


def vi(name, shape, dtype=TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, dtype, list(shape))


def slice_inits(tag, starts, ends, axes, steps, inits):
    """注册 Slice 的 const 输入（opset 13：data,starts,ends,axes,steps）。"""
    inits[tag + "_st"] = np.array(starts, dtype=np.int64)
    inits[tag + "_en"] = np.array(ends, dtype=np.int64)
    inits[tag + "_ax"] = np.array(axes, dtype=np.int64)
    inits[tag + "_sp"] = np.array(steps, dtype=np.int64)
    return [tag + "_st", tag + "_en", tag + "_ax", tag + "_sp"]


# ==================================================================== 主测试
def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_slice1d_")
    try:
        # ---------------------------------------------------------- 纯拷贝 Slice
        # 图输入 x [N,C,L] → MaxPool k=1 恒等（ncl1d lifted）→ Slice → y。
        # 用 f16 精确整数输入，纯拷贝最大误差应为 0。
        def pure_slice(tag, shape, starts, ends, axes, steps):
            _SEED[0] += 1
            x = exact_arr(shape, _SEED[0])
            inits = {}
            si = slice_inits("s", starts, ends, axes, steps, inits)
            ref = ref_slice(x, starts, ends, axes, steps)
            nodes = [
                helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1], strides=[1]),
                helper.make_node("Slice", ["p"] + si, ["y"]),
            ]
            out, res = run_model(tmp, tag, nodes, [vi("x", shape)], [vi("y", ref.shape)],
                                 inits, {"x": x}, "y")
            err = maxabs(out, ref)
            _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
            check(tag, out.shape == ref.shape and err <= ATOL_EXACT,
                  "shape=%s err=%.6g" % (list(out.shape), err))
            return res

        # axis 0 (N)：N=2，全取 / 尾取 / 负 start / step>1 / N=1
        pure_slice("n_axis0_all", (2, 4, 5), [0], [2], [0], [1])
        pure_slice("n_axis0_tail", (2, 4, 5), [1], [2], [0], [1])
        pure_slice("n_axis0_neg_start", (2, 4, 5), [-1], [2], [0], [1])
        pure_slice("n_axis0_step2", (2, 4, 5), [0], [2], [0], [2])
        pure_slice("n_axis0_n1", (1, 4, 5), [0], [1], [0], [1])

        # axis 1 (C)：C 非 8 对齐（Cp padding），正/负索引
        pure_slice("c_axis1_front", (1, 5, 5), [0], [3], [1], [1])   # C=5→3
        pure_slice("c_axis1_back", (1, 5, 5), [2], [5], [1], [1])
        pure_slice("c_axis1_neg", (1, 5, 5), [-2], [5], [1], [1])    # st=3
        pure_slice("c_axis1_mid", (2, 6, 4), [1], [5], [1], [1])     # C=6→4, N=2
        pure_slice("c_axis1_full", (1, 8, 5), [0], [8], [1], [1])    # C=8 恰对齐

        # axis 2 (L)：L 奇偶，正/负索引，step>1
        pure_slice("l_axis2_odd", (1, 4, 5), [0], [3], [2], [1])     # L=5→3 奇
        pure_slice("l_axis2_even", (1, 4, 4), [0], [2], [2], [1])    # L=4→2 偶
        pure_slice("l_axis2_neg", (1, 4, 5), [-3], [5], [2], [1])    # st=2
        pure_slice("l_axis2_step2", (1, 4, 6), [0], [6], [2], [2])   # L=6 step2 →3
        pure_slice("l_axis2_step3", (2, 4, 7), [1], [7], [2], [3])   # N=2 step3
        pure_slice("l_axis2_n2", (2, 4, 5), [0], [4], [2], [1])      # N=2

        # 负 axis：-1(=L)、-2(=C)、-3(=N)
        pure_slice("neg_axis_m1_L", (1, 4, 5), [0], [3], [-1], [1])
        pure_slice("neg_axis_m2_C", (1, 5, 5), [0], [3], [-2], [1])
        pure_slice("neg_axis_m3_N", (2, 4, 5), [0], [1], [-3], [1])

        # 单轴中段（start>0 且 end<dim）
        pure_slice("mid_segment_L", (2, 5, 6), [1], [4], [2], [1])   # L 中段

        # ---------------------------------------------------------- IO 输出布局
        res = pure_slice("io_layout_check", (1, 5, 5), [0], [3], [1], [1])
        oent = res.io_layout["outputs"]["y"]
        check("io_layout_ncl", oent.get("logical_layout") == "NCL",
              "logical_layout=%s" % oent.get("logical_layout"))
        check("io_layout_nhwc", oent.get("physical_layout") == "NHWC",
              "physical_layout=%s" % oent.get("physical_layout"))
        check("io_layout_shape", tuple(oent.get("logical_shape", ())) == (1, 3, 5),
              "logical_shape=%s" % (oent.get("logical_shape"),))

        # ---------------------------------------------------------- 链式 Conv1d→Slice→Relu
        def chain_conv_slice_relu(tag, xshape, wshape, starts, ends, axes, steps):
            N, Ci, L = xshape
            Co, Cig, K = wshape
            rng = np.random.default_rng(7)
            x = rng.standard_normal(xshape).astype(np.float32) * 0.5
            w = rng.standard_normal(wshape).astype(np.float32) * 0.3
            b = rng.standard_normal((Co,)).astype(np.float32) * 0.2
            inits = {"w": w, "b": b}
            si = slice_inits("s", starts, ends, axes, steps, inits)
            OL = (L - (K - 1) - 1) // 1 + 1
            ref_c = ref_conv1d(x, w, b)
            ref_s = ref_slice(ref_c, starts, ends, axes, steps)
            ref_y = ref_relu(ref_s)
            nodes = [
                helper.make_node("Conv", ["x", "w", "b"], ["c"],
                                 kernel_shape=[K], strides=[1], pads=[0, 0], group=1),
                helper.make_node("Slice", ["c"] + si, ["s_out"]),
                helper.make_node("Relu", ["s_out"], ["y"]),
            ]
            out, _res = run_model(tmp, tag, nodes, [vi("x", xshape)], [vi("y", ref_y.shape)],
                                  inits, {"x": x}, "y")
            err = maxabs(out, ref_y)
            _MAX_ERR["chain"] = max(_MAX_ERR["chain"], err)
            check(tag, out.shape == ref_y.shape and err <= ATOL_CHAIN,
                  "shape=%s err=%.6g" % (list(out.shape), err))

        chain_conv_slice_relu("chain_conv_slice_relu_L", (1, 4, 8), (4, 4, 3), [0], [5], [2], [1])
        chain_conv_slice_relu("chain_conv_slice_relu_C", (1, 4, 8), (6, 4, 3), [0], [4], [1], [1])
        chain_conv_slice_relu("chain_conv_slice_relu_N", (2, 4, 8), (4, 4, 3), [1], [2], [0], [1])

        # ---------------------------------------------------------- 链式 Slice→Concat（拼回原长）
        def chain_slice_concat(tag, shape):
            _SEED[0] += 1
            N, C, L = shape
            x = exact_arr(shape, _SEED[0])
            inits = {}
            si1 = slice_inits("s1", [0], [3], [2], [1], inits)
            si2 = slice_inits("s2", [3], [5], [2], [1], inits)
            nodes = [
                helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1], strides=[1]),
                helper.make_node("Slice", ["p"] + si1, ["a"]),
                helper.make_node("Slice", ["p"] + si2, ["b"]),
                helper.make_node("Concat", ["a", "b"], ["y"], axis=2),
            ]
            ref = ref_slice(x, [0], [5], [2], [1])  # 全取
            out, _res = run_model(tmp, tag, nodes, [vi("x", shape)], [vi("y", ref.shape)],
                                  inits, {"x": x}, "y")
            err = maxabs(out, ref)
            _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
            check(tag, out.shape == ref.shape and err <= ATOL_EXACT,
                  "shape=%s err=%.6g" % (list(out.shape), err))

        chain_slice_concat("chain_slice_concat_L", (1, 4, 5))
        chain_slice_concat("chain_slice_concat_L_n2", (2, 4, 6))

        # ---------------------------------------------------------- 链式 Slice→Pad
        def chain_slice_pad(tag, shape, starts, ends, axes, steps, pads):
            _SEED[0] += 1
            x = exact_arr(shape, _SEED[0])
            inits = {"pads": np.array(pads, dtype=np.int64)}
            si = slice_inits("s", starts, ends, axes, steps, inits)
            ref_s = ref_slice(x, starts, ends, axes, steps)
            ref_y = ref_pad_ncl(ref_s, pads)
            nodes = [
                helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1], strides=[1]),
                helper.make_node("Slice", ["p"] + si, ["s_out"]),
                helper.make_node("Pad", ["s_out", "pads"], ["y"]),
            ]
            out, _res = run_model(tmp, tag, nodes, [vi("x", shape)], [vi("y", ref_y.shape)],
                                  inits, {"x": x}, "y")
            err = maxabs(out, ref_y)
            _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
            check(tag, out.shape == ref_y.shape and err <= ATOL_EXACT,
                  "shape=%s err=%.6g" % (list(out.shape), err))

        chain_slice_pad("chain_slice_pad_L", (1, 4, 5), [0], [3], [2], [1], [0, 0, 1, 0, 0, 1])
        chain_slice_pad("chain_slice_pad_C", (1, 5, 5), [0], [3], [1], [1], [0, 0, 0, 0, 2, 0])

        # ---------------------------------------------------------- 链式 Slice→Conv1d
        def chain_slice_conv(tag, shape, starts, ends, axes, steps, wshape):
            rng = np.random.default_rng(13)
            x = rng.standard_normal(shape).astype(np.float32) * 0.5
            Co, Cig, K = wshape
            w = rng.standard_normal(wshape).astype(np.float32) * 0.3
            b = rng.standard_normal((Co,)).astype(np.float32) * 0.2
            inits = {"w": w, "b": b}
            si = slice_inits("s", starts, ends, axes, steps, inits)
            ref_s = ref_slice(x, starts, ends, axes, steps)
            ref_y = ref_conv1d(ref_s, w, b)
            nodes = [
                helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1], strides=[1]),
                helper.make_node("Slice", ["p"] + si, ["s_out"]),
                helper.make_node("Conv", ["s_out", "w", "b"], ["y"],
                                 kernel_shape=[K], strides=[1], pads=[0, 0], group=1),
            ]
            out, _res = run_model(tmp, tag, nodes, [vi("x", shape)], [vi("y", ref_y.shape)],
                                  inits, {"x": x}, "y")
            err = maxabs(out, ref_y)
            _MAX_ERR["chain"] = max(_MAX_ERR["chain"], err)
            check(tag, out.shape == ref_y.shape and err <= ATOL_CHAIN,
                  "shape=%s err=%.6g" % (list(out.shape), err))

        chain_slice_conv("chain_slice_conv_C", (1, 6, 8), [1], [5], [1], [1], (4, 4, 3))
        chain_slice_conv("chain_slice_conv_L", (1, 4, 8), [0], [6], [2], [1], (4, 4, 3))

        # ---------------------------------------------------------- fail-closed 负例
        def expect_slice_err(tag, shape, starts, ends, axes, steps, codes, out_shape):
            _SEED[0] += 1
            x = exact_arr(shape, _SEED[0])
            inits = {}
            si = slice_inits("s", starts, ends, axes, steps, inits)
            nodes = [
                helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1], strides=[1]),
                helper.make_node("Slice", ["p"] + si, ["y"]),
            ]

            def run():
                run_model(tmp, tag, nodes, [vi("x", shape)], [vi("y", out_shape)],
                          inits, {"x": x}, "y")
            expect_err(tag, run, codes)

        # C 轴 step>1 → fail-closed（NCL 通道轴无 step 拷贝）
        expect_slice_err("reject_c_step2", (1, 5, 5), [0], [5], [1], [2],
                         ("E_LOWERING",), (1, 3, 5))
        # 负 step → fail-closed（既有全局检查，lowering step<1）；用规范逆向 slice
        # start=4,end=0,step=-1（L=5 → 索引 4,3,2,1，length=4）让 importer shape 一致。
        expect_slice_err("reject_neg_step", (1, 4, 5), [4], [0], [2], [-1],
                         ("E_LOWERING",), (1, 4, 4))
        # 零尺寸输出 → fail-closed（E_SHAPE_INFER）
        expect_slice_err("reject_zero_out", (1, 4, 5), [2], [2], [2], [1],
                         ("E_SHAPE_INFER",), (1, 4, 0))
        # 输出 shape 不匹配 → fail-closed（E_SHAPE_INFER）
        expect_slice_err("reject_shape_mismatch", (1, 4, 5), [0], [3], [2], [1],
                         ("E_SHAPE_INFER",), (1, 4, 4))

        # 多轴 Slice → fail-closed（既有检查）
        def multi_axis():
            _SEED[0] += 1
            shape = (1, 4, 5)
            x = exact_arr(shape, _SEED[0])
            inits = {"st": np.array([0, 0], dtype=np.int64),
                     "en": np.array([1, 3], dtype=np.int64),
                     "ax": np.array([0, 2], dtype=np.int64),
                     "sp": np.array([1, 1], dtype=np.int64)}
            nodes = [
                helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1], strides=[1]),
                helper.make_node("Slice", ["p", "st", "en", "ax", "sp"], ["y"]),
            ]
            run_model(tmp, "reject_multi_axis", nodes, [vi("x", shape)],
                      [vi("y", (1, 4, 3))], inits, {"x": x}, "y")
        expect_err("reject_multi_axis", multi_axis, ("E_LOWERING",))

        # ---------------------------------------------------------- 汇总
        print("\n最大误差（纯 Slice 拷贝，f16 精确整数输入）= %.6g" % _MAX_ERR["exact"])
        print("最大误差（链式算子，f16 算术）= %.6g" % _MAX_ERR["chain"])
        print("容差：ATOL_EXACT=%g, ATOL_CHAIN=%g" % (ATOL_EXACT, ATOL_CHAIN))
        print("SUMMARY %d passed, %d failed" % (_PASS, _FAIL))
        return 0 if _FAIL == 0 else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
