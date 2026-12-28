#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 rank-3 NCL [N,C,L] f16 Split 主机 lowering 测试（仅主机 / interpret 对拍）。

覆盖：
  * axis N(0)/C(1)/L(2) 与负 axis（-1/-2/-3 归一化），N=1/2，C 非 8 对齐（逐段 Cp 对齐），
    L 奇偶，非均匀 split 段与等分（num_outputs 推断），2/3 输出。
  * 上游 MaxPool k=1 恒等生产者（ncl1d lifted）与 Conv1d 生产者。
  * 下游 Relu/Concat 链、多输出图 IO（每输出 logical_layout=NCL / physical=NHWC）。
  * fail-closed：split 段和 != 轴维、零尺寸段、axis 越界。

参考实现为独立 numpy fp32；对拍经 xmnpu_lowering.lower_graph + xmnpu_graph_compiler
compile_graph/interpret（f16 物理 NHWC [N,1,L,Cp]）。纯 Split 为逐元素拷贝（无算术），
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

ATOL_EXACT = 1e-6
ATOL_CHAIN = 2e-2

_PASS = 0
_FAIL = 0
_MAX_ERR = {"exact": 0.0, "chain": 0.0}
_SEED = [0]


def check(name, cond, detail=""):
    global _PASS, _FAIL
    ok = bool(cond)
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


def run_model_multi(tmp, name, nodes, inputs, outputs, inits, feeds, out_names, opset=13):
    """Lower + interpret + unpack 多个输出；返回 {out_name: fp32 逻辑数组} 与结果。"""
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
    outs = {}
    for on in out_names:
        oent = res.io_layout["outputs"][on]
        outs[on] = LM.unpack_output(oent, env[oent["buffer"]])
    return outs, res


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
    r = np.random.default_rng(1000 + seed_off)
    return r.integers(-8, 9, size=shape).astype(np.float32)


# ------------------------------------------------------------------ 参考实现
def ref_split(x, axis, split_sizes):
    return np.split(x, np.cumsum(split_sizes)[:-1], axis=axis)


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


def vi(name, shape, dtype=TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, dtype, list(shape))


def split_shapes(shape, axis, split_sizes):
    """按 split 段计算各输出逻辑 shape。"""
    shp = list(shape)
    out = []
    for s in split_sizes:
        o = list(shp)
        o[axis] = s
        out.append(tuple(o))
    return out


# ==================================================================== 主测试
def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_split1d_")
    try:
        # ---------------------------------------------------------- 纯拷贝 Split
        # 图输入 x [N,C,L] → MaxPool k=1 恒等（ncl1d lifted）→ Split → y0,y1,...
        def pure_split(tag, shape, axis, split_sizes, use_split_input=True):
            _SEED[0] += 1
            N, C, L = shape
            x = exact_arr(shape, _SEED[0])
            inits = {}
            ynames = ["y%d" % i for i in range(len(split_sizes))]
            if use_split_input:
                inits["sp"] = np.array(split_sizes, dtype=np.int64)
                node = helper.make_node("Split", ["p", "sp"], ynames, axis=axis)
            else:
                node = helper.make_node("Split", ["p"], ynames, axis=axis)
            nodes = [
                helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1], strides=[1]),
                node,
            ]
            refs = ref_split(x, axis, split_sizes)
            oshapes = split_shapes(shape, axis, split_sizes)
            outs, res = run_model_multi(tmp, tag, nodes, [vi("x", shape)],
                                        [vi(n, s) for n, s in zip(ynames, oshapes)],
                                        inits, {"x": x}, ynames)
            err = 0.0
            shape_ok = True
            for i, (on, ref) in enumerate(zip(ynames, refs)):
                e = maxabs(outs[on], ref)
                err = max(err, e)
                if outs[on].shape != ref.shape:
                    shape_ok = False
            _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
            check(tag, shape_ok and err <= ATOL_EXACT,
                  "shapes=%s err=%.6g" % ([list(o.shape) for o in refs], err))
            return outs, res

        # axis 0 (N)：N=2 等分、N=4 等分、N=4 非均匀、N=2 三段
        pure_split("n_axis0_2_11", (2, 4, 5), 0, [1, 1])
        pure_split("n_axis0_4_22", (4, 4, 5), 0, [2, 2])
        pure_split("n_axis0_4_13", (4, 4, 5), 0, [1, 3])
        pure_split("n_axis0_2_11_attr", (2, 4, 5), 0, [1, 1], use_split_input=False)

        # axis 1 (C)：非对齐 C、非均匀段、3 段、恰对齐
        pure_split("c_axis1_6_24", (1, 6, 5), 1, [2, 4])
        pure_split("c_axis1_5_14", (1, 5, 5), 1, [1, 4])
        pure_split("c_axis1_6_123", (1, 6, 4), 1, [1, 2, 3])
        pure_split("c_axis1_8_44", (1, 8, 5), 1, [4, 4])
        pure_split("c_axis1_5_23_nonalign", (2, 5, 4), 1, [2, 3])

        # axis 2 (L)：奇偶 L、非均匀、3 段
        pure_split("l_axis2_6_24", (1, 4, 6), 2, [2, 4])
        pure_split("l_axis2_5_23", (1, 4, 5), 2, [2, 3])
        pure_split("l_axis2_6_33", (1, 4, 6), 2, [3, 3])
        pure_split("l_axis2_7_133", (2, 4, 7), 2, [1, 3, 3])
        pure_split("l_axis2_4_22_n2", (2, 4, 4), 2, [2, 2])

        # 负 axis：-1(=L)、-2(=C)、-3(=N)
        pure_split("neg_axis_m1_L", (1, 4, 6), -1, [2, 4])
        pure_split("neg_axis_m2_C", (1, 6, 5), -2, [2, 4])
        pure_split("neg_axis_m3_N", (2, 4, 5), -3, [1, 1])

        # ---------------------------------------------------------- 多输出 IO 布局
        outs, res = pure_split("io_layout_multi", (1, 6, 5), 1, [2, 4])
        for i in range(2):
            oent = res.io_layout["outputs"]["y%d" % i]
            check("io_layout_multi_y%d_ncl" % i, oent.get("logical_layout") == "NCL",
                  "logical_layout=%s" % oent.get("logical_layout"))
            check("io_layout_multi_y%d_nhwc" % i, oent.get("physical_layout") == "NHWC",
                  "physical_layout=%s" % oent.get("physical_layout"))

        # ---------------------------------------------------------- 链式 Split→Relu（每段）
        def chain_split_relu(tag, shape, axis, split_sizes):
            _SEED[0] += 1
            N, C, L = shape
            x = exact_arr(shape, _SEED[0])
            inits = {"sp": np.array(split_sizes, dtype=np.int64)}
            ynames = ["y%d" % i for i in range(len(split_sizes))]
            nodes = [
                helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1], strides=[1]),
                helper.make_node("Split", ["p", "sp"], ynames, axis=axis),
            ]
            for i in range(len(split_sizes)):
                nodes.append(helper.make_node("Relu", [ynames[i]], ["r%d" % i]))
            refs = ref_split(x, axis, split_sizes)
            oshapes = split_shapes(shape, axis, split_sizes)
            rnames = ["r%d" % i for i in range(len(split_sizes))]
            outs, _res = run_model_multi(tmp, tag, nodes, [vi("x", shape)],
                                         [vi(n, s) for n, s in zip(rnames, oshapes)],
                                         inits, {"x": x}, rnames)
            err = 0.0
            for i, ref in enumerate(refs):
                err = max(err, maxabs(outs["r%d" % i], ref_relu(ref)))
            _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
            check(tag, err <= ATOL_EXACT, "err=%.6g" % err)

        chain_split_relu("chain_split_relu_C", (1, 6, 5), 1, [2, 4])
        chain_split_relu("chain_split_relu_L", (1, 4, 6), 2, [2, 4])
        chain_split_relu("chain_split_relu_N", (2, 4, 5), 0, [1, 1])

        # ---------------------------------------------------------- 链式 Split→Concat（拼回）
        def chain_split_concat(tag, shape, axis, split_sizes):
            _SEED[0] += 1
            N, C, L = shape
            x = exact_arr(shape, _SEED[0])
            inits = {"sp": np.array(split_sizes, dtype=np.int64)}
            ynames = ["y%d" % i for i in range(len(split_sizes))]
            nodes = [
                helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1], strides=[1]),
                helper.make_node("Split", ["p", "sp"], ynames, axis=axis),
                helper.make_node("Concat", ynames, ["y"], axis=axis),
            ]
            ref = x  # 拼回原样
            outs, _res = run_model_multi(tmp, tag, nodes, [vi("x", shape)],
                                         [vi("y", shape)], inits, {"x": x}, ["y"])
            err = maxabs(outs["y"], ref)
            _MAX_ERR["exact"] = max(_MAX_ERR["exact"], err)
            check(tag, outs["y"].shape == ref.shape and err <= ATOL_EXACT,
                  "shape=%s err=%.6g" % (list(outs["y"].shape), err))

        chain_split_concat("chain_split_concat_C", (1, 6, 5), 1, [2, 4])
        chain_split_concat("chain_split_concat_L", (1, 4, 6), 2, [2, 4])
        chain_split_concat("chain_split_concat_N", (2, 4, 5), 0, [1, 1])

        # ---------------------------------------------------------- 链式 Conv1d→Split→Relu
        def chain_conv_split_relu(tag, xshape, wshape, axis, split_sizes):
            N, Ci, L = xshape
            Co, _, K = wshape
            rng = np.random.default_rng(31)
            x = rng.standard_normal(xshape).astype(np.float32) * 0.5
            w = rng.standard_normal(wshape).astype(np.float32) * 0.3
            b = rng.standard_normal((Co,)).astype(np.float32) * 0.2
            inits = {"w": w, "b": b, "sp": np.array(split_sizes, dtype=np.int64)}
            OL = (L - (K - 1) - 1) // 1 + 1
            ref_c = ref_conv1d(x, w, b)
            refs = ref_split(ref_c, axis, split_sizes)
            # split 轴维必须等于 Conv 输出对应维
            ynames = ["y%d" % i for i in range(len(split_sizes))]
            nodes = [
                helper.make_node("Conv", ["x", "w", "b"], ["c"],
                                 kernel_shape=[K], strides=[1], pads=[0, 0], group=1),
                helper.make_node("Split", ["c", "sp"], ynames, axis=axis),
            ]
            for i in range(len(split_sizes)):
                nodes.append(helper.make_node("Relu", [ynames[i]], ["r%d" % i]))
            oshapes = split_shapes(ref_c.shape, axis, split_sizes)
            rnames = ["r%d" % i for i in range(len(split_sizes))]
            outs, _res = run_model_multi(tmp, tag, nodes, [vi("x", xshape)],
                                         [vi(n, s) for n, s in zip(rnames, oshapes)],
                                         inits, {"x": x}, rnames)
            err = 0.0
            for i, ref in enumerate(refs):
                err = max(err, maxabs(outs["r%d" % i], ref_relu(ref)))
            _MAX_ERR["chain"] = max(_MAX_ERR["chain"], err)
            check(tag, err <= ATOL_CHAIN, "err=%.6g" % err)

        # Conv 输出 C=6，沿 C split [2,4]
        chain_conv_split_relu("chain_conv_split_relu_C", (1, 4, 8), (6, 4, 3), 1, [2, 4])
        # Conv 输出 L=6，沿 L split [2,4]
        chain_conv_split_relu("chain_conv_split_relu_L", (1, 4, 8), (4, 4, 3), 2, [2, 4])

        # ---------------------------------------------------------- fail-closed 负例
        def expect_split_err(tag, shape, axis, split_sizes, codes, use_split_input=True):
            _SEED[0] += 1
            x = exact_arr(shape, _SEED[0])
            inits = {}
            ynames = ["y%d" % i for i in range(len(split_sizes))]
            if use_split_input:
                inits["sp"] = np.array(split_sizes, dtype=np.int64)
                node = helper.make_node("Split", ["p", "sp"], ynames, axis=axis)
            else:
                node = helper.make_node("Split", ["p"], ynames, axis=axis)
            nodes = [
                helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1], strides=[1]),
                node,
            ]
            oshapes = split_shapes(shape, axis, split_sizes)

            def run():
                run_model_multi(tmp, tag, nodes, [vi("x", shape)],
                                [vi(n, s) for n, s in zip(ynames, oshapes)],
                                inits, {"x": x}, ynames)
            expect_err(tag, run, codes)

        # split 段和 != 轴维 → importer/lowering fail-closed（E_SHAPE_INFER）
        expect_split_err("reject_sum_mismatch", (1, 6, 5), 1, [2, 3], ("E_SHAPE_INFER",))
        # 零尺寸段 → 零尺寸输出 fail-closed（E_SHAPE_INFER）
        expect_split_err("reject_zero_part", (1, 4, 5), 1, [0, 4], ("E_SHAPE_INFER",))
        # axis 越界 → E_ATTR_VALUE（importer _norm_axis_ctx 先于 shape 一致性拒绝）
        def axis_oob():
            _SEED[0] += 1
            shape = (1, 4, 5)
            x = exact_arr(shape, _SEED[0])
            inits = {"sp": np.array([2, 2], dtype=np.int64)}
            nodes = [
                helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1], strides=[1]),
                helper.make_node("Split", ["p", "sp"], ["y0", "y1"], axis=3),
            ]
            run_model_multi(tmp, "reject_axis_oob", nodes, [vi("x", shape)],
                            [vi("y0", shape), vi("y1", shape)], inits, {"x": x}, ["y0", "y1"])
        expect_err("reject_axis_oob", axis_oob, ("E_ATTR_VALUE",))

        # ---------------------------------------------------------- 汇总
        print("\n最大误差（纯 Split 拷贝，f16 精确整数输入）= %.6g" % _MAX_ERR["exact"])
        print("最大误差（链式算子，f16 算术）= %.6g" % _MAX_ERR["chain"])
        print("容差：ATOL_EXACT=%g, ATOL_CHAIN=%g" % (ATOL_EXACT, ATOL_CHAIN))
        print("SUMMARY %d passed, %d failed" % (_PASS, _FAIL))
        return 0 if _FAIL == 0 else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
