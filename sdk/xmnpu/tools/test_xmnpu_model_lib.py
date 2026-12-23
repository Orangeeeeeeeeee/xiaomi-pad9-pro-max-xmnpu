#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_xmnpu_model_lib.py - tools/xmnpu_model_lib.py 本地测试（真实运行，不接设备）。

运行：
  tools/mlvenv/bin/python tools/test_xmnpu_model_lib.py

覆盖：
  * 构造小模型（onnx.helper）：动态 batch/opset 升级/needs_shape/自定义 op 失败/IR<4
    initializer 输入保留/initializer 输入剥离/u8 量化/f16/exact；
  * 真实已下载模型（models/onnx/mnist.onnx、super_resolution.onnx，如存在）在临时工作区
    走 prepare + ORT oracle + golden + 报告 + models.json 全流程（不污染仓库产物）；
  * 误差比较：f32/f16 ULP 容差、逐位一致、NaN/±0/shape mismatch、compare_outputs；
  * CLI：--info / --compare；仓库 .gitignore 与大文件排除；manifest 校验。
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_model_lib as ML  # noqa: E402

PASSED = []
FAILED = []


def check(cond, msg=""):
    if not cond:
        raise AssertionError(msg or "check failed")


def test(fn):
    PASSED.append(fn)
    return fn


# ---------------------------------------------------------------- model builders
def _save(model, path):
    onnx.checker.check_model(model)
    onnx.save_model(model, path)
    return path


def make_tiny_cnn_dyn(path, batch_dim="N", hw=(8, 8), opset=11, ir_version=None, depthwise=False):
    """input x [batch,3,H,W] -> Conv -> Relu -> GlobalAveragePool -> Flatten -> Gemm -> Softmax -> y"""
    rng = np.random.default_rng(0)
    W = rng.standard_normal((4, 3, 3, 3)).astype(np.float32) * 0.2
    B = np.zeros(4, dtype=np.float32)
    W2 = rng.standard_normal((2, 4)).astype(np.float32) * 0.2  # Gemm transB=1: B=[N,K]=[2,4]
    B2 = np.zeros(2, dtype=np.float32)
    x_shape = [batch_dim, 3]
    for d in hw:
        x_shape.append(d if isinstance(d, int) else d)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, x_shape)
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [batch_dim if isinstance(batch_dim, str) else batch_dim, 2])
    inits = [
        numpy_helper.from_array(W, "conv.w"),
        numpy_helper.from_array(B, "conv.b"),
        numpy_helper.from_array(W2, "fc.w"),
        numpy_helper.from_array(B2, "fc.b"),
    ]
    nodes = [
        helper.make_node("Conv", ["x", "conv.w", "conv.b"], ["c1"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("GlobalAveragePool", ["r1"], ["g1"]),
        helper.make_node("Flatten", ["g1"], ["f1"], axis=1),
        helper.make_node("Gemm", ["f1", "fc.w", "fc.b"], ["g2"], transB=1),
        helper.make_node("Softmax", ["g2"], ["y"], axis=1),
    ]
    model = helper.make_model(helper.make_graph(nodes, "tiny_cnn_dyn", [x], [y], inits),
                              opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = int(ir_version if ir_version is not None else (7 if opset >= 11 else 6))
    return _save(model, path)


def make_tiny_u8(path):
    """x f32 [1,4] -> QuantizeLinear(scale 0.5, zp 128) -> y u8"""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.UINT8, [1, 4])
    inits = [
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "scale"),
        numpy_helper.from_array(np.array(128, dtype=np.uint8), "zp"),
    ]
    nodes = [helper.make_node("QuantizeLinear", ["x", "scale", "zp"], ["y"])]
    model = helper.make_model(helper.make_graph(nodes, "tiny_u8", [x], [y], inits),
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    return _save(model, path)


def make_tiny_f16(path):
    """x f16 [1,4] -> Cast f32 -> Relu -> Cast f16 -> y f16"""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 4])
    nodes = [
        helper.make_node("Cast", ["x"], ["x32"], to=TensorProto.FLOAT),
        helper.make_node("Relu", ["x32"], ["r32"]),
        helper.make_node("Cast", ["r32"], ["y"], to=TensorProto.FLOAT16),
    ]
    model = helper.make_model(helper.make_graph(nodes, "tiny_f16", [x], [y]),
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    return _save(model, path)


def make_tiny_init_input(path, opset=13, ir_version=8):
    """MatMul(x[1,2], W[2,3] initializer)；W 同时出现在 graph.input（旧风格）。"""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    w_vi = helper.make_tensor_value_info("W", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
    W = np.arange(6, dtype=np.float32).reshape(2, 3) * 0.1
    nodes = [helper.make_node("MatMul", ["x", "W"], ["y"])]
    g = helper.make_graph(nodes, "tiny_init_input", [x, w_vi], [y],
                          [numpy_helper.from_array(W, "W")])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = int(ir_version)
    return _save(model, path)


def make_tiny_custom(path):
    """自定义域 op：可序列化/checker 通过，但 ORT 无实现 -> prepare 失败路径。"""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    nodes = [helper.make_node("MyOp", ["x"], ["y"], domain="com.example")]
    model = helper.make_model(helper.make_graph(nodes, "tiny_custom", [x], [y]),
                              opset_imports=[helper.make_opsetid("", 13),
                                             helper.make_opsetid("com.example", 1)])
    model.ir_version = 7
    onnx.save_model(model, path)
    return path


def make_tiny_i8(path):
    """x int8 [1,4] -> DequantizeLinear -> Relu -> QuantizeLinear -> y int8"""
    x = helper.make_tensor_value_info("x", TensorProto.INT8, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.INT8, [1, 4])
    inits = [
        numpy_helper.from_array(np.array(0.25, dtype=np.float32), "scale"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "zp"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "scale", "zp"], ["xf"]),
        helper.make_node("Relu", ["xf"], ["rf"]),
        helper.make_node("QuantizeLinear", ["rf", "scale", "zp"], ["y"]),
    ]
    model = helper.make_model(helper.make_graph(nodes, "tiny_i8", [x], [y], inits),
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    return _save(model, path)


# ---------------------------------------------------------------- tests: inputs
@test
def test_input_generation():
    spec = [
        {"name": "x", "shape": [1, 3, 4, 4], "dtype": "float32", "rule": "uniform[-1,1]", "seed": 0},
        {"name": "u", "shape": [1, 5], "dtype": "uint8", "rule": "randint[0,255]", "seed": 0},
        {"name": "i", "shape": [2], "dtype": "int8", "rule": "randint[-128,127]", "seed": 0},
        {"name": "b", "shape": [2], "dtype": "bool", "rule": "randint[0,1]", "seed": 0},
        {"name": "h", "shape": [1, 4], "dtype": "float16", "rule": "uniform[-1,1]", "seed": 0},
        {"name": "p", "shape": [1, 3], "dtype": "float32", "rule": "uniform[0,1]", "seed": 0},
    ]
    a = ML.make_inputs(spec, seed=0)
    b = ML.make_inputs(spec, seed=0)
    c = ML.make_inputs(spec, seed=1)
    check(set(a) == {"x", "u", "i", "b", "h", "p"})
    for k in a:
        check(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape)
        check(a[k].tobytes() == b[k].tobytes(), "seed 0 not reproducible for %s" % k)
    check(a["x"].tobytes() != c["x"].tobytes(), "different seed gave same x")
    check(a["x"].dtype == np.float32 and a["x"].shape == (1, 3, 4, 4))
    check(float(a["x"].min()) >= -1.0 and float(a["x"].max()) <= 1.0)
    check(a["p"].min() >= 0.0 and a["p"].max() <= 1.0)
    check(a["u"].min() >= 0 and a["u"].max() <= 255)
    check(a["i"].min() >= -128 and a["i"].max() <= 127)
    check(a["b"].dtype == np.bool_)
    check(a["h"].dtype == np.float16)
    # 动态 shape 拒绝
    try:
        ML.make_inputs([{"name": "x", "shape": ["N", 3], "dtype": "float32", "rule": "uniform[-1,1]"}])
        raise AssertionError("dynamic shape should raise")
    except ML.ModelLibError:
        pass
    # 未知规则拒绝
    try:
        ML.make_inputs([{"name": "x", "shape": [2], "dtype": "float32", "rule": "normal[0,1]"}])
        raise AssertionError("unknown rule should raise")
    except ML.ModelLibError:
        pass
    # build_input_spec 默认规则
    info = {"inputs": [{"name": "x", "dtype": "float32", "shape": [1, 3]},
                       {"name": "q", "dtype": "uint8", "shape": [1]}]}
    sp = ML.build_input_spec(info, seed=0)
    check(sp[0]["rule"] == "uniform[-1,1]" and sp[1]["rule"] == "randint[0,255]")


# ---------------------------------------------------------------- tests: prepare
@test
def test_prepare_constructed(tmp):
    out = os.path.join(tmp, "prepared_dyn.onnx")
    src = make_tiny_cnn_dyn(os.path.join(tmp, "tiny_cnn_dyn.onnx"), batch_dim="N", hw=(8, 8), opset=11)
    res = ML.prepare_model(src, out)
    check(res["status"] == "ok", res)
    check(res["converted_opset"] and res["opset"]["ai.onnx"] == 13, res["opset"])
    check(res["opset_original"]["ai.onnx"] == 11)
    check(res["self_check"]["onnx_checker"] and res["self_check"]["ort_loadable"], res["self_check"])
    check(os.path.exists(out) and res["output_sha256"] == ML.sha256_file(out))
    info = ML.inspect_model(out)
    check(info["opset"] == 13)
    check(info["inputs"][0]["shape"] == [1, 3, 8, 8], info["inputs"])
    check(info["outputs"][0]["shape"] == [1, 2], info["outputs"])
    check(info["op_counts"].get("Conv") == 1 and info["op_counts"].get("Softmax") == 1)
    check(info["op_gap"]["v1_target"] and any(x["op"] == "Gemm" for x in info["op_gap"]["v1_target"]))
    # 幂等：再次 prepare 结果稳定
    res2 = ML.prepare_model(src, out)
    check(res2["output_sha256"] == res["output_sha256"], "prepare not deterministic")

    # 动态空间维：无 override -> needs_shape；有 override -> ok
    src_hw = make_tiny_cnn_dyn(os.path.join(tmp, "tiny_hw.onnx"), batch_dim="N", hw=("H", "W"), opset=13)
    r_hw = ML.prepare_model(src_hw, os.path.join(tmp, "tiny_hw_p.onnx"))
    check(r_hw["status"] == "needs_shape", (r_hw["status"], r_hw["dynamic_inputs"]))
    check([x["tensor"] for x in r_hw["dynamic_inputs"]] == ["x"])
    r_hw2 = ML.prepare_model(src_hw, os.path.join(tmp, "tiny_hw_p2.onnx"), shape_overrides={"x": [1, 3, 8, 8]})
    check(r_hw2["status"] == "ok", r_hw2["errors"])
    check(r_hw2["shape_overrides"] == {"x": [1, 3, 8, 8]})
    check(ML.inspect_model(os.path.join(tmp, "tiny_hw_p2.onnx"))["inputs"][0]["shape"] == [1, 3, 8, 8])
    # 未指定输入名（单输入）shape override
    r_hw3 = ML.prepare_model(src_hw, os.path.join(tmp, "tiny_hw_p3.onnx"), shape_overrides={None: [1, 3, 8, 8]})
    check(r_hw3["status"] == "ok")

    # initializer 输入：IR>=4 剥离；IR<4 保留（checker 要求）且 info 过滤
    src_init = make_tiny_init_input(os.path.join(tmp, "tiny_init.onnx"), opset=13, ir_version=8)
    r_init = ML.prepare_model(src_init, os.path.join(tmp, "tiny_init_p.onnx"))
    check(r_init["status"] == "ok", r_init["errors"])
    check(r_init["dropped_initializer_inputs"] == ["W"], r_init["dropped_initializer_inputs"])
    info = ML.inspect_model(os.path.join(tmp, "tiny_init_p.onnx"))
    check(info["input_names"] == ["x"] and info["initializers"] == 1, info)

    src_old = make_tiny_init_input(os.path.join(tmp, "tiny_old.onnx"), opset=9, ir_version=3)
    r_old = ML.prepare_model(src_old, os.path.join(tmp, "tiny_old_p.onnx"))
    check(r_old["status"] == "ok", (r_old["status"], r_old["errors"]))
    check(r_old["converted_opset"] and r_old["opset"]["ai.onnx"] == 13)
    check(r_old["initializer_inputs"] == ["W"], r_old["initializer_inputs"])
    check(any("initializer-name graph inputs" in w for w in r_old["warnings"]), r_old["warnings"])
    info = ML.inspect_model(os.path.join(tmp, "tiny_old_p.onnx"))
    check(info["input_names"] == ["x"], info["input_names"])

    # 自定义 op：prepare 记录错误、状态 failed、不产出文件
    src_custom = make_tiny_custom(os.path.join(tmp, "tiny_custom.onnx"))
    out_custom = os.path.join(tmp, "tiny_custom_p.onnx")
    r_custom = ML.prepare_model(src_custom, out_custom)
    check(r_custom["status"] == "failed", r_custom)
    check(any("ort_load" in e for e in r_custom["errors"]), r_custom["errors"])
    check(not os.path.exists(out_custom))
    gap = ML.inspect_model(src_custom)["op_gap"]
    check([x["op"] for x in gap["custom"]] == ["com.example::MyOp"], gap["custom"])
    # 源文件不存在
    r_missing = ML.prepare_model(os.path.join(tmp, "nope.onnx"), os.path.join(tmp, "nope_p.onnx"))
    check(r_missing["status"] == "failed" and "not found" in r_missing["errors"][0])


# ---------------------------------------------------------------- tests: oracle/golden
@test
def test_oracle_golden(tmp):
    src = make_tiny_cnn_dyn(os.path.join(tmp, "tiny_o.onnx"), batch_dim=1, hw=(8, 8), opset=13)
    info = ML.inspect_model(src)
    spec = ML.build_input_spec(info, seed=0)
    feeds = ML.make_inputs(spec, seed=0)
    golden_path = os.path.join(tmp, "golden.npz")
    res = ML.run_oracle(src, feeds, repeat=2, save_golden=golden_path,
                        meta={"id": "tiny", "seed": 0})
    outs = res.pop("_outputs")
    check(res["self_check"]["bitwise_exact"] and res["self_check"]["repeat"] == 2)
    check(res["self_check"]["max_abs"] == 0.0)
    check(list(outs) == ["y"] and outs["y"].shape == (1, 2) and outs["y"].dtype == np.float32)
    check(res["golden"]["path"].endswith("golden.npz") and os.path.exists(golden_path))
    check(res["outputs"][0]["sha256"] == ML.sha256_array(outs["y"]))
    check(res["oracle_version"] if "oracle_version" in res else res["ort_version"] == ort.__version__)
    check(res["inputs"][0]["sha256"] == ML.sha256_array(feeds["x"]))

    g = ML.load_golden_npz(golden_path)
    check(g["meta"]["id"] == "tiny" and g["meta"]["seed"] == 0)
    check(np.array_equal(g["inputs"]["x"], feeds["x"]))
    check(np.array_equal(g["outputs"]["y"], outs["y"]))
    # 加载后重跑：逐位一致
    orc2 = ML.run_oracle(src, g["inputs"], repeat=1)
    outs2 = orc2.pop("_outputs")
    check(outs2["y"].tobytes() == g["outputs"]["y"].tobytes())
    # 缺失输入报错
    try:
        ML.run_oracle(src, {}, repeat=1)
        raise AssertionError("missing feed should raise")
    except ML.ModelLibError:
        pass
    # golden 保存/加载往返（量化 u8 输出）
    src_u8 = make_tiny_u8(os.path.join(tmp, "tiny_u8.onnx"))
    feeds_u8 = ML.make_inputs(ML.build_input_spec(ML.inspect_model(src_u8), seed=0), seed=0)
    r_u8 = ML.run_oracle(src_u8, feeds_u8, repeat=2, save_golden=os.path.join(tmp, "u8.npz"))
    o_u8 = r_u8.pop("_outputs")
    check(o_u8["y"].dtype == np.uint8 and r_u8["self_check"]["bitwise_exact"])
    g_u8 = ML.load_golden_npz(os.path.join(tmp, "u8.npz"))
    check(np.array_equal(g_u8["outputs"]["y"], o_u8["y"]))
    # f16 模型 golden + 自动精度判定
    src_f16 = make_tiny_f16(os.path.join(tmp, "tiny_f16.onnx"))
    feeds_f16 = ML.make_inputs(ML.build_input_spec(ML.inspect_model(src_f16), seed=0), seed=0)
    r_f16 = ML.run_oracle(src_f16, feeds_f16, repeat=2, save_golden=os.path.join(tmp, "f16.npz"))
    o_f16 = r_f16.pop("_outputs")
    check(o_f16["y"].dtype == np.float16)
    cmp = ML.compare_outputs(o_f16, o_f16, precision="auto")
    check(cmp["pass"] and cmp["outputs"][0]["precision"] == "f16", cmp)


# ---------------------------------------------------------------- tests: ULP/compare
@test
def test_ulp_and_compare():
    # ---- f16 基本 ULP：1.0 与下一个 f16 值
    a = np.array([1.0], dtype=np.float16)
    b = np.nextafter(a, np.float16(2.0))
    d, info = ML.ulp_diff(a, b)
    check(d[0] == 1.0, d)
    check(info["ulp_basis"] == "ieee_ordered_uint")
    check(ML.ulp_diff(a, a)[0][0] == 0.0)
    # f16 ref(f32) 先 cast 到 f16：f32 1.0+2^-10 与 f16 1.0 差 1 ULP
    ref32 = np.array([1.0 + 2.0 ** -10], dtype=np.float32)
    test16 = np.array([1.0], dtype=np.float16)
    d2, info2 = ML.ulp_diff(ref32, test16)
    check(info2["cast_ref_to"] == "float16", info2)
    check(d2[0] == 1.0, d2)
    # ---- f32 ULP 已知值
    x = np.array([1.0], dtype=np.float32)
    y = np.nextafter(x, np.float32(2.0))
    check(ML.ulp_diff(x, y)[0][0] == 1.0)
    check(ML.ulp_diff(np.array([0.0], np.float32), np.array([-0.0], np.float32))[0][0] == 0.0)
    check(ML.ulp_diff(np.array([1.0], np.float32), np.array([-1.0], np.float32))[0][0] > 1e9)
    # inf vs max finite 相邻
    mf = np.finfo(np.float32).max
    check(ML.ulp_diff(np.array([np.inf], np.float32), np.array([mf], np.float32))[0][0] == 1.0)
    # NaN 规则
    dn, infon = ML.ulp_diff(np.array([np.nan], np.float32), np.array([np.nan], np.float32))
    check(dn[0] == 0.0 and infon["nan_mismatch"] == 0)
    dn2, infon2 = ML.ulp_diff(np.array([np.nan], np.float32), np.array([1.0], np.float32))
    check(infon2["nan_mismatch"] == 1 and dn2[0] > 1e9)
    # 整数：整数差即 ULP
    check(ML.ulp_diff(np.array([3], np.int8), np.array([5], np.int8))[0][0] == 2.0)

    rng = np.random.default_rng(0)
    base = rng.uniform(-2, 2, size=(4, 8)).astype(np.float32)
    # 完全相同
    c = ML.compare_arrays(base, base.copy())
    check(c["pass"] and c["bitwise_exact"] and c["max_abs"] == 0.0 and c["max_ulp"] == 0.0)
    check(c["precision"] == "f32" and c["atol"] == 1e-4 and c["rtol"] == 1e-4)
    check(c["ulp_histogram"]["0"] == base.size)
    # f32 容差内 / 外
    c_in = ML.compare_arrays(base, base + 1e-5)
    check(c_in["pass"] and c_in["close_count"] == base.size and not c_in["bitwise_exact"])
    c_out = ML.compare_arrays(base, base + 5e-3)
    check(not c_out["pass"] and c_out["mismatch_count"] > 0)
    # 相对容差：大值允许较大绝对差
    big = np.array([1000.0], dtype=np.float32)
    check(ML.compare_arrays(big, big * (1 + 5e-5))["pass"])
    check(not ML.compare_arrays(big, big * (1 + 5e-4))["pass"])
    # NaN / 数值不一致
    rn = base.copy()
    tn = base.copy()
    rn[0, 0] = np.nan
    tn[0, 0] = np.nan
    cn = ML.compare_arrays(rn, tn, precision="exact")
    check(cn["pass"], cn)
    tn2 = base.copy()
    cn2 = ML.compare_arrays(rn, tn2, precision="f32")
    check(not cn2["pass"] and cn2["nonfinite_mismatch"] == 1, cn2)
    # f16：1 ULP / 2 ULP 允许，3 ULP 拒绝（即使 atol=2e-2 覆盖 abs）
    r16 = np.array([1.0, 2.0, -1.5], dtype=np.float16)
    t16_1 = np.nextafter(r16, np.float16(4.0))
    c1 = ML.compare_arrays(r16, t16_1, precision="f16")
    check(c1["pass"] and c1["max_ulp"] == 1.0 and c1["precision"] == "f16", c1)
    check(c1["atol"] == 2e-2 and c1["rtol"] == 2e-2 and c1["max_ulp_allowed"] == 2)
    t16_2 = np.nextafter(t16_1, np.float16(4.0))
    check(ML.compare_arrays(r16, t16_2, precision="f16")["max_ulp"] == 2.0)
    t16_3 = np.nextafter(t16_2, np.float16(4.0))
    c3 = ML.compare_arrays(r16, t16_3, precision="f16")
    check(c3["max_ulp"] == 3.0 and not c3["pass"], c3)
    check(not c3["pass_atol_rtol"] is False)  # 3 ULP at 1.0 = 0.00293 < atol 0.02 -> close=True
    check(c3["pass_atol_rtol"] and not c3["pass_ulp"])
    # auto 判定：f16 ref/test -> f16；整数 -> exact
    check(ML.compare_arrays(r16, t16_1, precision="auto")["precision"] == "f16")
    # 量化/整数：逐位一致
    q_ref = np.array([0, 1, 127, 255], dtype=np.uint8)
    q_same = q_ref.copy()
    q_diff = q_ref.copy()
    q_diff[2] = 126
    cq = ML.compare_arrays(q_ref, q_same, precision="auto")
    check(cq["pass"] and cq["precision"] == "exact" and cq["bitwise_exact"], cq)
    cq2 = ML.compare_arrays(q_ref, q_diff, precision="auto")
    check(not cq2["pass"] and cq2["bitwise_mismatch_count"] == 1 and cq2["mismatch_count"] == 1, cq2)
    i8_ref = np.array([-128, -1, 0, 127], dtype=np.int8)
    i8_test = i8_ref.copy()
    i8_test[1] = 0
    ci = ML.compare_arrays(i8_ref, i8_test, precision="i8")
    check(not ci["pass"] and ci["precision"] == "exact" and ci["max_ulp"] == 1.0)
    # dtype 不同但数值一致 -> bitwise_exact False（exact 不通过）
    cdt = ML.compare_arrays(np.array([1, 2], dtype=np.int32), np.array([1, 2], dtype=np.int64),
                            precision="exact")
    check(not cdt["dtype_ok"] and not cdt["pass"] and cdt["max_abs"] == 0.0)
    # shape mismatch
    csh = ML.compare_arrays(np.zeros((2, 2)), np.zeros((4,)))
    check(not csh["shape_ok"] and not csh["pass"])
    # 空数组
    ce = ML.compare_arrays(np.zeros((0,), np.float32), np.zeros((0,), np.float32))
    check(ce["pass"] and ce["n_elements"] == 0)
    # compare_outputs 多输出 + 缺失/多余
    ref_o = {"a": base, "b": q_ref}
    tst_o = {"a": base, "b": q_same}
    co = ML.compare_outputs(ref_o, tst_o)
    check(co["pass"] and len(co["outputs"]) == 2)
    co_miss = ML.compare_outputs(ref_o, {"a": base})
    check(not co_miss["pass"] and co_miss["missing_outputs"] == ["b"])
    co_extra = ML.compare_outputs({"a": base}, {"a": base, "z": base})
    check(not co_extra["pass"] and co_extra["extra_outputs"] == ["z"])
    # f16 文本规则：ref f32 vs test f16 的 compare_arrays 自动 ULP cast 口径
    ref_f = np.array([1.0], dtype=np.float32)
    test_f16 = np.array([1.0], dtype=np.float16)
    c_cross = ML.compare_arrays(ref_f, test_f16, precision="f16")
    check(c_cross["pass"] and c_cross["ulp"]["cast_ref_to"] == "float16", c_cross)


# ---------------------------------------------------------------- tests: CLI
@test
def test_cli_info_and_compare(tmp):
    src = make_tiny_cnn_dyn(os.path.join(tmp, "cli_model.onnx"), batch_dim=1, hw=(8, 8), opset=13)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = ML.main(["--info", src])
    check(rc == 0, rc)
    info = json.loads(buf.getvalue())
    check(info["inputs"][0]["name"] == "x" and info["op_counts"]["Conv"] == 1)
    check(info["op_gap"]["v1_target"] and info["custom_ops"] == [])

    # 构造 golden 与候选 npz，测试 --compare
    g_path = os.path.join(tmp, "ref.npz")
    rng = np.random.default_rng(0)
    arr = rng.uniform(-1, 1, size=(2, 4)).astype(np.float32)
    ML.save_golden_npz(g_path, {"x": arr}, {"y": arr * 2}, {"id": "t"})
    cand_ok = os.path.join(tmp, "cand_ok.npz")
    ML.save_golden_npz(cand_ok, {"x": arr}, {"y": arr * 2 + 1e-6}, {"id": "t"})
    cand_bad = os.path.join(tmp, "cand_bad.npz")
    ML.save_golden_npz(cand_bad, {"x": arr}, {"y": arr * 2 + 0.01}, {"id": "t"})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc_ok = ML.main(["--compare", g_path, cand_ok])
    res_ok = json.loads(buf.getvalue())
    check(rc_ok == 0 and res_ok["pass"], (rc_ok, res_ok))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc_bad = ML.main(["--compare", g_path, cand_bad])
    res_bad = json.loads(buf.getvalue())
    check(rc_bad == 1 and not res_bad["pass"], (rc_bad, res_bad))
    # 普通 npz（非 golden 命名）也能比较
    plain_ref = os.path.join(tmp, "plain_ref.npz")
    np.savez(plain_ref, y=arr * 2)
    plain_cand = os.path.join(tmp, "plain_cand.npz")
    np.savez(plain_cand, y=arr * 2)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc_p = ML.main(["--compare", plain_ref, plain_cand, "--precision", "f32"])
    check(rc_p == 0 and json.loads(buf.getvalue())["pass"])
    # 未知 precision 报错
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        rc_badp = ML.main(["--compare", g_path, cand_ok, "--precision", "nope"])
    check(rc_badp == 2)


# ---------------------------------------------------------------- tests: full pipeline in temp workspace
@contextlib.contextmanager
def patched_workspace(root):
    """把 ML 的全局路径切到临时工作区，退出恢复。"""
    names = ["ROOT", "MODELS_DIR", "SOURCES_PATH", "MANIFEST_PATH", "MODELS_JSON_PATH",
             "ONNX_DIR", "PREPARED_DIR", "GOLDEN_DIR", "REPORTS_DIR"]
    old = {n: getattr(ML, n) for n in names}
    try:
        ML.ROOT = root
        ML.MODELS_DIR = os.path.join(root, "models")
        ML.SOURCES_PATH = os.path.join(ML.MODELS_DIR, "sources.json")
        ML.MANIFEST_PATH = os.path.join(ML.MODELS_DIR, "manifest.json")
        ML.MODELS_JSON_PATH = os.path.join(ML.MODELS_DIR, "models.json")
        ML.ONNX_DIR = os.path.join(ML.MODELS_DIR, "onnx")
        ML.PREPARED_DIR = os.path.join(ML.MODELS_DIR, "prepared")
        ML.GOLDEN_DIR = os.path.join(ML.MODELS_DIR, "golden")
        ML.REPORTS_DIR = os.path.join(ML.MODELS_DIR, "reports")
        for d in (ML.MODELS_DIR, ML.ONNX_DIR, ML.PREPARED_DIR, ML.GOLDEN_DIR, ML.REPORTS_DIR):
            os.makedirs(d, exist_ok=True)
        yield
    finally:
        for n, v in old.items():
            setattr(ML, n, v)


@test
def test_full_pipeline(tmp):
    ws = os.path.join(tmp, "ws")
    src_dir = os.path.join(ws, "models", "onnx")
    os.makedirs(src_dir, exist_ok=True)
    entries = []

    def add(mid, cat, prio, builder):
        builder(os.path.join(src_dir, mid + ".onnx"))
        entries.append({"id": mid, "category": cat, "path": "test/" + mid,
                        "url": "file://" + mid, "desc": "constructed " + mid, "priority": prio})

    add("t_dyn", "test", "P0", lambda p: make_tiny_cnn_dyn(p, batch_dim="N", hw=(8, 8), opset=11))
    add("t_u8", "quant", "P1", make_tiny_u8)
    add("t_i8", "quant", "P1", make_tiny_i8)
    add("t_f16", "test", "P0", make_tiny_f16)
    add("t_init", "test", "P1", lambda p: make_tiny_init_input(p, opset=13, ir_version=8))
    add("t_old", "test", "P1", lambda p: make_tiny_init_input(p, opset=9, ir_version=3))
    add("t_custom", "test", "P1", make_tiny_custom)
    add("t_hw", "test", "P1", lambda p: make_tiny_cnn_dyn(p, batch_dim="N", hw=("H", "W"), opset=13))
    # 真实模型（如已下载）：复制到临时工作区，验证真实 prepare/oracle 流程
    real_copies = {}
    for rid in ("mnist", "super_resolution"):
        rp = os.path.join(ROOT, "models", "onnx", rid + ".onnx")
        if os.path.exists(rp):
            shutil.copy2(rp, os.path.join(src_dir, rid + ".onnx"))
            real_copies[rid] = rp
            entries.append({"id": rid, "category": "real", "path": "real/" + rid,
                            "url": "file://" + rid, "desc": "real zoo model", "priority": "P0"})
    # 未下载模型
    entries.append({"id": "t_missing", "category": "test", "path": "test/missing",
                    "url": "file://missing", "desc": "not downloaded", "priority": "P1"})
    with open(os.path.join(ws, "models", "sources.json"), "w", encoding="utf-8") as f:
        json.dump({"source_repo": ML.SOURCE_REPO, "license": "test", "models": entries}, f, indent=2)

    with patched_workspace(ws):
        # ---- build（prepare + models.json）
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            doc = ML.build_models_json(seed=0)
        check(doc["model_count"] == len(entries))
        check(os.path.exists(ML.MODELS_JSON_PATH))
        ont = json.loads(open(ML.MODELS_JSON_PATH, encoding="utf-8").read())
        check(ont["target_opset"] == 13 and ont["default_seed"] == 0)
        m = ont["models"]
        # t_dyn: opset 13 + batch 1 + 输出静态 [1,2]
        check(m["t_dyn"]["status"] == "prepared", m["t_dyn"]["status"])
        check(m["t_dyn"]["opset"] == 13 and m["t_dyn"]["prepared"]["opset"] == 13)
        check(m["t_dyn"]["inputs"][0]["shape"] == [1, 3, 8, 8])
        check(m["t_dyn"]["outputs"][0]["shape"] == [1, 2])
        check(m["t_dyn"]["op_counts"]["Conv"] == 1 and m["t_dyn"]["op_counts"]["Softmax"] == 1)
        check(m["t_dyn"]["op_gap"]["v1_target"] and m["t_dyn"]["op_gap"]["extension"] == [])
        check(m["t_dyn"]["input_spec"][0]["rule"] == "uniform[-1,1]")
        check(os.path.exists(os.path.join(ws, "models", m["t_dyn"]["prepared"]["path"].replace("models/", "", 1)))
              or os.path.exists(os.path.join(ws, m["t_dyn"]["prepared"]["path"])))
        check(m["t_dyn"]["prepare"]["opset_original"]["ai.onnx"] == 11)
        check(m["t_dyn"]["prepare"]["converted_opset"] is True)
        # 量化/初始化输入/旧 IR
        check(m["t_u8"]["status"] == "prepared" and m["t_u8"]["inputs"][0]["dtype"] == "float32")
        check(m["t_u8"]["outputs"][0]["dtype"] == "uint8")
        check(m["t_i8"]["inputs"][0]["dtype"] == "int8")
        check(m["t_f16"]["inputs"][0]["dtype"] == "float16")
        check(m["t_init"]["prepare"]["dropped_initializer_inputs"] == ["W"])
        check(m["t_init"]["input_names"] == ["x"])
        check(m["t_old"]["status"] == "prepared" and m["t_old"]["prepare"]["converted_opset"])
        check(m["t_old"]["input_names"] == ["x"])
        # 失败/待 shape/未下载
        check(m["t_custom"]["status"] == "prepare_failed")
        check(any("ort_load" in e for e in m["t_custom"]["prepare"]["errors"]))
        check("op_gap" not in m["t_custom"] or not m["t_custom"].get("op_gap"))
        check(m["t_hw"]["status"] == "needs_shape")
        check(m["t_hw"]["prepare"]["dynamic_inputs"][0]["tensor"] == "x")
        check(m["t_missing"]["status"] == "not_downloaded")
        check(doc["status_counts"].get("prepare_failed") == 1, doc["status_counts"])
        check(doc["status_counts"].get("needs_shape") == 1, doc["status_counts"])
        check(doc["status_counts"].get("not_downloaded") == 1, doc["status_counts"])
        # op gap 汇总包含 t_custom 的 custom? t_custom 未产出 prepared，不进汇总；检查 v1_target 汇总
        check("Softmax" in doc["op_gap_summary"]["classes"]["v1_target"]["ops"])
        check("t_custom" not in doc["op_gap_summary"]["classes"]["v1_target"]["models"])

        # ---- oracle（含 golden 保存 + reports）
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            doc2 = ML.run_oracle_for_models(seed=0, repeat=2, rebuild=False)
        m2 = doc2["models"]
        check(m2["t_dyn"]["status"] == "oracle_ok", m2["t_dyn"]["status"])
        check(m2["t_dyn"]["oracle"]["self_check"]["bitwise_exact"] is True)
        check(m2["t_dyn"]["oracle"]["self_check"]["runs"] == 2)
        check(m2["t_dyn"]["golden"]["path"].endswith("t_dyn.npz"))
        check(os.path.exists(os.path.join(ws, "models", "golden", "t_dyn.npz")))
        check(os.path.exists(os.path.join(ws, "models", "reports", "t_dyn.json")))
        for rid in ("t_u8", "t_i8", "t_f16", "t_init", "t_old", "t_dyn"):
            check(m2[rid]["status"] == "oracle_ok", (rid, m2[rid]["status"]))
            check(m2[rid]["oracle"]["self_check"]["bitwise_exact"], rid)
        check(m2["t_custom"]["status"] == "prepare_failed")
        check(m2["t_hw"]["status"] == "needs_shape")
        check(m2["t_missing"]["status"] == "not_downloaded")
        for rid in real_copies:
            check(m2[rid]["status"] == "oracle_ok", (rid, m2[rid].get("status"), m2[rid].get("oracle")))
            check(m2[rid]["oracle"]["self_check"]["bitwise_exact"], rid)
            check(m2[rid]["opset"] == 13, rid)
            check(os.path.exists(os.path.join(ws, "models", "golden", rid + ".npz")))
        # mnist 真实模型：静态输入与 op 清单
        if "mnist" in real_copies:
            check(m2["mnist"]["inputs"][0]["shape"] == [1, 1, 28, 28])
            check(m2["mnist"]["op_counts"]["Conv"] == 2)
            check(m2["mnist"]["outputs"][0]["shape"] == [1, 10])
            check(m2["mnist"]["prepare"]["converted_opset"] is True)
        if "super_resolution" in real_copies:
            check(m2["super_resolution"]["inputs"][0]["shape"] == [1, 1, 224, 224])
            check(m2["super_resolution"]["outputs"][0]["shape"] == [1, 1, 672, 672])
            check(len(m2["super_resolution"]["prepare"]["dropped_initializer_inputs"]) == 8)
        # 报告 JSON 字段
        rep = json.load(open(os.path.join(ws, "models", "reports", "t_dyn.json"), encoding="utf-8"))
        check(rep["id"] == "t_dyn" and rep["seed"] == 0 and rep["oracle"]["provider"] == "CPUExecutionProvider")
        check(rep["oracle"]["outputs"][0]["dtype"] == "float32")
        check(rep["oracle"]["golden"]["sha256"] == m2["t_dyn"]["oracle"]["golden"]["sha256"])
        check(rep["self_check"]["bitwise_exact"] is True)
        idx = json.load(open(os.path.join(ws, "models", "reports", "index.json"), encoding="utf-8"))
        check(idx["models"]["t_dyn"]["status"] == "oracle_ok")
        # 重建 models.json 不丢 oracle 结果（prepared sha 未变）
        doc3 = ML.build_models_json(seed=0)
        check(doc3["models"]["t_dyn"].get("oracle") is not None)
        check(doc3["models"]["t_dyn"]["status"] == "oracle_ok")

        # ---- verify golden（重跑 ORT 与保存 golden 逐位/容差一致）
        rows = {r["id"]: r for r in ML.verify_golden(seed=0)}
        for rid in ("t_dyn", "t_u8", "t_i8", "t_f16", "t_init", "t_old", *real_copies):
            r = rows[rid]
            check(r["status"] == "ok" and r["pass"] and r["inputs_reproduced"], (rid, r))
            check(r["max_abs"] == 0.0 and r["max_ulp"] == 0.0, (rid, r))
        check(rows["t_custom"]["status"] == "skip_no_prepared")
        # 篡改 golden 后 verify 应失败（f32 容差外）
        gpath = os.path.join(ws, "models", "golden", "t_dyn.npz")
        g = ML.load_golden_npz(gpath)
        bad = dict(g["outputs"])
        bad["y"] = bad["y"] + 0.5
        ML.save_golden_npz(gpath, g["inputs"], bad, g["meta"])
        rows2 = {r["id"]: r for r in ML.verify_golden(only=["t_dyn"], seed=0)}
        check(rows2["t_dyn"]["status"] == "mismatch" and not rows2["t_dyn"]["pass"], rows2["t_dyn"])
        # 还原 golden 后 CLI --verify-golden 返回 0
        ML.run_oracle_for_models(only=["t_dyn"], seed=0, repeat=1, rebuild=False, quiet=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ML.main(["--verify-golden", "--only", "t_dyn", "--json"])
        check(rc == 0, (rc, buf.getvalue()[:200]))

        # ---- CLI --build / --list / --summary / --oracle（临时工作区）
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ML.main(["--build", "--force"])
        check(rc == 0, rc)
        check("t_dyn" in buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ML.main(["--list"])
        check(rc == 0 and "t_dyn" in buf.getvalue() and "t_custom" in buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ML.main(["--summary"])
        check(rc == 0 and "op" in buf.getvalue() or "v1_target" in buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ML.main(["--oracle", "--only", "t_dyn", "--no-golden"])
        check(rc == 0 and "ORAC" in buf.getvalue(), (rc, buf.getvalue()[:300]))
        # 再次 --oracle 保存 golden 便于后续（不强制）
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ML.main(["--oracle", "--only", "t_dyn"])
        check(rc == 0)


# ---------------------------------------------------------------- tests: repo artifacts
@test
def test_repo_models_artifacts():
    """真实仓库状态检查（若尚未下载/生成则跳过对应子项）。"""
    # .gitignore 大文件排除
    gi_path = os.path.join(ROOT, "models", ".gitignore")
    if os.path.exists(gi_path):
        gi = open(gi_path, encoding="utf-8").read()
        for pat in ("onnx/", "prepared/", "golden/*"):
            check(pat in gi, "models/.gitignore missing %r" % pat)
    else:
        raise AssertionError("models/.gitignore missing")
    # README 存在
    check(os.path.exists(os.path.join(ROOT, "models", "README.md")))
    # 真实下载/清单（已下载时）
    man_path = os.path.join(ROOT, "models", "manifest.json")
    if os.path.exists(man_path):
        man = json.load(open(man_path, encoding="utf-8"))
        check(len(man.get("models", {})) >= 15, len(man.get("models", {})))
        for mid, m in man["models"].items():
            check(m.get("sha256") and m.get("size", 0) > 0, mid)
        row = ML.download_status(only=["mnist"])
        if row and row[0]["state"] != "missing":
            check(row[0]["state"] == "ok", row[0])
    doc_path = os.path.join(ROOT, "models", "models.json")
    if os.path.exists(doc_path):
        doc = json.load(open(doc_path, encoding="utf-8"))
        check(doc.get("target_opset") == 13)
        models = doc.get("models", {})
        # P0 原 18 个 ONNX Model Zoo 模型 + P4 本地导出的非 CNN/异形状模型；
        # 数量以 sources.json 为准（当前 23），不再硬编码 18。
        check(doc.get("model_count") == len(models), doc.get("model_count"))
        check(len(models) >= 18, len(models))
        src_doc = json.load(open(os.path.join(ROOT, "models", "sources.json"),
                                 encoding="utf-8"))
        check(len(models) == len(src_doc.get("models", [])),
              (len(models), len(src_doc.get("models", []))))
        for mid, e in models.items():
            if e.get("status") in ("not_downloaded", "downloading"):
                continue
            check(e.get("priority") in ("P0", "P1"), mid)
            check(e.get("category"), mid)
            if e.get("status") in ("prepared", "oracle_ok", "needs_shape"):
                check(e["opset"] == 13, (mid, e.get("opset")))
                check(e["prepared"]["path"].endswith(mid + ".onnx"), mid)
                check(isinstance(e.get("op_counts"), dict) and e["op_counts"], mid)
                check(isinstance(e.get("inputs"), list), mid)
                check(isinstance(e.get("outputs"), list), mid)
                check(isinstance(e.get("input_spec"), list) and e["input_spec"], mid)
                check(os.path.exists(os.path.join(ROOT, e["prepared"]["path"])), mid)
        for mid in ("mnist", "mobilenetv2", "super_resolution"):
            e = models.get(mid)
            if e and e.get("status") != "not_downloaded" and e.get("prepared"):
                check(e["status"] == "oracle_ok", (mid, e["status"]))
                check(e.get("golden") and os.path.exists(os.path.join(ROOT, e["golden"]["path"])), mid)
        # 真实模型 golden 校验（仅 mnist/super_resolution 小模型，快速）
        for mid in ("mnist", "super_resolution"):
            e = models.get(mid)
            if e and e.get("status") == "oracle_ok" and e.get("golden"):
                rows = {r["id"]: r for r in ML.verify_golden(only=[mid], seed=0)}
                check(rows[mid]["status"] == "ok" and rows[mid]["pass"], rows[mid])
                check(rows[mid]["max_abs"] == 0.0 and rows[mid]["max_ulp"] == 0.0)
        # 18+ 模型中 P0 烟雾三个优先级标注
        for mid in ("mnist", "mobilenetv2", "super_resolution"):
            if mid in models:
                check(models[mid]["priority"] == "P0", mid)
        # 报告 JSON 存在
        for mid, e in models.items():
            if e.get("status") == "oracle_ok":
                rp = os.path.join(ROOT, "models", "reports", mid + ".json")
                check(os.path.exists(rp), rp)
                rep = json.load(open(rp, encoding="utf-8"))
                check(rep["oracle"]["self_check"]["bitwise_exact"] is True, mid)
                if mid in ("mobilenetv2_int8", "shufflenetv2_int8"):
                    check(rep["oracle"]["provider"] == "ReferenceEvaluator", mid)
                    check(rep["oracle"]["self_check"]["max_abs"] == 0.0, mid)
                    check(rep.get("golden_source") == ML.REFERENCE_GOLDEN_SOURCE, mid)
                    check(rep["oracle"]["golden"]["golden_source"] == ML.REFERENCE_GOLDEN_SOURCE, mid)
                    diff = rep.get("legacy_ort_diff") or {}
                    check(diff.get("outputs") and diff.get("total_diff_count", 0) > 0, mid)
                else:
                    check(rep["seed"] == 0 and rep["oracle"]["provider"] == "CPUExecutionProvider", mid)
    # 真实已下载模型 oracle 可直接运行（不经 temp copy）
    real_mnist = os.path.join(ROOT, "models", "onnx", "mnist.onnx")
    if os.path.exists(real_mnist):
        info = ML.inspect_model(real_mnist)
        check(info["op_counts"]["Conv"] == 2 and info["opset"] == 12)
        check(info["inputs"][0]["shape"] == [1, 1, 28, 28])
        # prepare 到临时目录（真实模型）并 ORT 推理，golden sha 与仓库 manifest 一致
        tmpd = tempfile.mkdtemp(prefix="xmnpu_model_real_")
        try:
            out = os.path.join(tmpd, "mnist_p.onnx")
            r = ML.prepare_model(real_mnist, out)
            check(r["status"] == "ok" and r["converted_opset"] and r["opset"]["ai.onnx"] == 13, r)
            feeds = ML.make_inputs(ML.build_input_spec(ML.inspect_model(out), seed=0), seed=0)
            orc = ML.run_oracle(out, feeds, repeat=2)
            outs = orc.pop("_outputs")
            check(orc["self_check"]["bitwise_exact"] and outs["Plus214_Output_0"].shape == (1, 10))
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)


# ---------------------------------------------------------------- tests: quant reference golden
@test
def test_quant_reference_golden():
    """int8 模型 golden 改用 ReferenceEvaluator/规范口径；保留旧 ORT golden 并记录差异。"""
    check(ML.uses_reference_golden({"op_counts": {"QLinearConv": 1}}) is True)
    check(ML.uses_reference_golden({"op_counts": {"QuantizeLinear": 1}}) is True)
    check(ML.uses_reference_golden({"op_counts": {"Conv": 2}}) is False)
    cases = {
        "mobilenetv2_int8": {"diff": 915, "max_abs": 2.2420241832733154},
        "shufflenetv2_int8": {"diff": 774, "max_abs": 1.2068002223968506},
    }
    doc_path = os.path.join(ROOT, "models", "models.json")
    doc = json.load(open(doc_path, encoding="utf-8")) if os.path.exists(doc_path) else {}
    for mid, exp in cases.items():
        ps = ML.golden_paths_for_model(mid)
        check(ps["reference"].endswith(mid + ".ref.npz") and ps["alias"].endswith(mid + ".npz")
              and ps["legacy_ort"].endswith(mid + ".ort.npz"), ps)
        for p in ps.values():
            check(os.path.exists(p), p)
        g_ref = ML.load_golden_npz(ps["reference"])
        g_alias = ML.load_golden_npz(ps["alias"])
        g_ort = ML.load_golden_npz(ps["legacy_ort"])
        check(np.array_equal(g_ref["outputs"]["output"], g_alias["outputs"]["output"]), mid)
        check(g_ref["meta"].get("golden_source") == ML.REFERENCE_GOLDEN_SOURCE, mid)
        check(g_ref["meta"].get("provider") == "ReferenceEvaluator", mid)
        check(g_ref["meta"].get("reference_backend") == ML.REFERENCE_BACKEND, mid)
        check(g_ref["meta"].get("onnx_version") == onnx.__version__, mid)
        # 旧 ORT golden 保真（原 CPUExecutionProvider 产物）
        check(g_ort["meta"].get("provider") == "CPUExecutionProvider", mid)
        check(g_ort["meta"].get("golden_source") is None, mid)
        # 保存的解释器 golden 与当前 ReferenceEvaluator 重跑逐位一致
        orc = ML.run_reference_oracle(ML.prepared_path_for(mid) if hasattr(ML, "prepared_path_for")
                                      else os.path.join(ROOT, "models", "prepared", mid + ".onnx"),
                                      g_ref["inputs"], repeat=1)
        outs = orc.pop("_outputs")
        check(orc["self_check"]["bitwise_exact"] and orc["self_check"]["max_abs"] == 0.0, mid)
        check(outs["output"].tobytes() == g_ref["outputs"]["output"].tobytes(), mid)
        check(orc["golden_source"] == ML.REFERENCE_GOLDEN_SOURCE, mid)
        # 报告、models.json 与 legacy diff 字段
        rep = json.load(open(os.path.join(ROOT, "models", "reports", mid + ".json"), encoding="utf-8"))
        check(rep["status"] == "ok" and rep["oracle"]["provider"] == "ReferenceEvaluator", mid)
        check(rep["golden_source"] == ML.REFERENCE_GOLDEN_SOURCE, mid)
        diff = rep["legacy_ort_diff"]
        out_diff = diff["outputs"]["output"]
        check(out_diff["diff_count"] == exp["diff"], (mid, out_diff["diff_count"]))
        check(abs(out_diff["max_abs"] - exp["max_abs"]) < 1e-6, (mid, out_diff["max_abs"]))
        check(out_diff["n_elements"] == 1000 and out_diff["equal"] is False, mid)
        old_hist = os.path.join(ROOT, "models", "reports", mid + "_ort_oracle_history.json")
        check(os.path.exists(old_hist), old_hist)
        e = (doc.get("models") or {}).get(mid, {})
        if e:
            check(e.get("golden_source") == ML.REFERENCE_GOLDEN_SOURCE, mid)
            check(e["golden"]["path"].endswith(mid + ".ref.npz"), e["golden"])
            check(e["golden"].get("legacy_ort", "").endswith(mid + ".ort.npz"), e["golden"])
            check((e.get("oracle") or {}).get("provider") == "ReferenceEvaluator", mid)
        rows = {r["id"]: r for r in ML.verify_golden(only=[mid], seed=0)}
        r = rows[mid]
        check(r["status"] == "ok" and r["pass"] and r["max_abs"] == 0.0 and r["max_ulp"] == 0.0, r)
        check(r.get("golden_source") == ML.REFERENCE_GOLDEN_SOURCE, r)
        check(r["golden_path"].endswith(mid + ".ref.npz"), r)


# ---------------------------------------------------------------- runner
def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_model_test_")
    try:
        for i, fn in enumerate(PASSED, 1):
            t0 = __import__("time").perf_counter()
            try:
                if fn.__code__.co_argcount == 1:
                    fn(tmp)
                else:
                    fn()
                print("PASS %2d/%d %-32s %6.2fs" % (i, len(PASSED), fn.__name__, __import__("time").perf_counter() - t0))
            except Exception as e:  # noqa: BLE001
                import traceback
                print("FAIL %2d/%d %-32s %s: %s" % (i, len(PASSED), fn.__name__, type(e).__name__, e))
                traceback.print_exc()
                FAILED.append((fn.__name__, str(e)))
        print("=" * 60)
        print("test_xmnpu_model_lib: %d/%d passed" % (len(PASSED) - len(FAILED), len(PASSED)))
        if FAILED:
            for name, err in FAILED:
                print("  FAILED %s: %s" % (name, err))
            return 1
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
