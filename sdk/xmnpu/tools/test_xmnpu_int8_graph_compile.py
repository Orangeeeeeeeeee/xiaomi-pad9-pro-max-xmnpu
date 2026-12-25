#!/usr/bin/env python3
"""test_xmnpu_int8_graph_compile.py — P1 int8 离线整图编译：真实量化模型 compile→plan→interpret。

范围（task-107 + int8-shuffle，host-only，不触设备/adb）：
* 整图 ``models/prepared/mobilenetv2_int8.onnx``（69 节点：QDQ + 52 QLinearConv
  + 11 QLinearAdd + QGAP + QLinearMatMul + Reshape）：``compile_model`` 走
  P1 量化路由，由 ``xmnpu_int8_ops.lower_graph`` 展开为 190,564 个原生 GC
  节点并生成真实 plan（约 102 MB，非假 plan）；注入固定 golden 输入后
  ``GC.interpret`` 与 ``models/golden/mobilenetv2_int8.ref.npz`` 的输出逐位
  0 mismatch（输出 sha256 08e522ed…）。
* 整图 ``models/prepared/shufflenetv2_int8.onnx``（189 节点：56 QLinearConv +
  QLinearAdd/QLinearMatMul/QGAP + 32 Reshape + 16 Concat + 16 Transpose +
  13 Split + 1 MaxPool + 1 ReduceMean + QDQ）：``lower_graph`` 将 layout
  节点展开为现有 LO copy2d/gather，MaxPool 走 u8→f16 现有 pool 原语，
  ReduceMean 走已验证的逐平面 f32 求和 + simple2 精确 /49 配方，整图
  ``compile_model`` 生成约 42 MB 真实 plan；``GC.interpret`` 与
  ``models/golden/shufflenetv2_int8.ref.npz`` 逐位 0 mismatch（输出 sha256
  3f13694c…，golden 文件实际路径 ``shufflenetv2_int8.ref.npz``）。
* QDQ 最小切片（复用 mobile input QuantizeLinear 的真实 per-tensor 参数
  scale=0.018658448, zp=114）：per-tensor QDQ 语义节点降为 elem_affine_f32 /
  dense_u8_f32 / quant_u8 / copy2d，plan.xkg 生成成功；GC.interpret 与 ONNX
  Runtime CPU golden 逐位 0 mismatch（固定种子 20261223）。
* CLI ``xmnpu_compile.py`` 同模型生成 plan；``--analyze-only``（人类可读输出）
  不触发 ``KeyError 'plan_bytes'``。
* --opt/--memplan 组合对支持的 QDQ 切片仍逐位一致。
* out_dir 写 plan 时同时物化动态 elem ELF（report["elem_elf"] /
  CompileResult.elem_elf_path/elem_elf_sha256）；int8 的 exactconv 节点显式
  引用 ``exactconv_int8.elf``（不再出现 stock ``exactconv.elf``），out_dir
  可重复编译且不冲突。
* B6 token 拆分：int8 路径的 stock_quant 节点显式 ``elf="quant_stock.elf"``
  （源 ``artifacts/xmnpu/quantraw/quant.elf``，内核 ``Quant_Infloat_...``），
  ``quant_u8`` 仍用 ``quant.elf``（``artifacts/xmnpu/kernels/quant.elf``）；
  两个 basename 可同时放在 flat 设备 ELF 目录，不再重名互斥。
* 负例：对 shuffle 语义 IR 注入未覆盖的 pool/reduce/concat/split 几何给结构化
  ``E_INT8_OP_UNSUPPORTED``（不静默近似、无新 kernel/plan）；per-axis QDQ
  保持语义节点并给 ``E_INT8_QDQ_UNSUPPORTED``（CLI exit 2、无 plan.xkg、无裸
  traceback）；
  dtype/shape 错误给 ``E_DTYPE`` / ``E_SHAPE_INFER``（带 node/op 诊断）。
  ``xmnpu_int8_ops.compile_node`` 作为 per-node hook 仍按契约拒绝语义节点
  （``E_INT8_COMPILE_NOTIMPL``）。

运行：tools/mlvenv/bin/python tools/test_xmnpu_int8_graph_compile.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS_DIR)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import onnx  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

import xmnpu_compile as XC  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_ir as IR  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
import xmnpu_onnx_importer as IM  # noqa: E402
import xmnpu_onnx_int8 as I8  # noqa: E402
import xmnpu_int8_ops as I8OPS  # noqa: E402

MOBILE_INT8 = os.path.join(ROOT, "models", "prepared", "mobilenetv2_int8.onnx")
SHUFFLE_INT8 = os.path.join(ROOT, "models", "prepared", "shufflenetv2_int8.onnx")
GOLDEN_NPZ = os.path.join(ROOT, "models", "golden", "mobilenetv2_int8.ref.npz")
CLI = os.path.join(TOOLS_DIR, "xmnpu_compile.py")

SEED = 20261223
INPUT_SHAPE = (1, 3, 224, 224)
SEED_INPUT_SHA = "ec1dd121ec12b8e3250360466fc3b2e30486de0176ed474cf914a820241cf76d"
GOLDEN_SHA = "224db80bc8d2036a455900e0230d14ac1cf1e44a7fc286a05a44f6abc0727410"
FROZEN_PLAN_SHA = "ebea6112a703bec2ee0e19dd325aef577d74ab5479e0a6da29a9c3c5647abdfb"
MOBILE_OUTPUT_SHA = "08e522ed27ab402a45e784de93eb0d515d2b072f178d450a16d1cc0511ae7981"
MOBILE_PLAN_SHA = "9331300080b4e1402dc92ec96edf2281f4df06cc23c41dc8c00c1b08bc648747"
MOBILE_PLAN_BYTES = 102439872
MOBILE_ELEM_ELF = "elem_226d4e10.elf"
MOBILE_ELEM_ELF_BYTES = 273640
MOBILE_ELEM_ELF_SHA = "c70657f46ba658599a8e9af684c09faf6af12e5323fc94c287844eb93ffe3192"
MOBILE_EXACTCONV8_REFS = 1342
MOBILE_QUANT_U8_REFS = 0
MOBILE_QUANT_STOCK_REFS = 978
SHUFFLE_FEED_SHA = "ac57334788540116659ce7c7946950333b8d7ae7a7a1f1a43ecb3b0e3c8b3408"
SHUFFLE_GOLDEN_SHA = "3f13694c3151b054165b1d4b6e9d5d16bc0b587cde527da511e5a58bdb180cdb"
SHUFFLE_PLAN_SHA = "5e032335746a4020469e3adcd9173e65afb3fa984320e2b5106ef2cbdac46047"
SHUFFLE_PLAN_BYTES = 42184731
SHUFFLE_ELEM_ELF = "elem_38c1c161.elf"
SHUFFLE_ELEM_ELF_BYTES = 68264
SHUFFLE_ELEM_ELF_SHA = "b0c9008ccca483f00fcdec08e27a3643b14df964c346f1969b8992f870595c5e"
SHUFFLE_EXACTCONV8_REFS = 665
SHUFFLE_QUANT_U8_REFS = 1
SHUFFLE_QUANT_STOCK_REFS = 439
QUANT_STOCK_KERNEL = "Quant_Infloat_Scalefloat_Outuint8_t_Gen"
QUANT_ELF_SHA = "cfe94bbb4c9d22dc1c2c4658f16116a6ad3f44e4b9c4243f6942b16d494c5ef6"
QUANT_STOCK_ELF_SHA = "7277158824abe5f1d9ebdf4fa25d6402e0fffc54156ef2425edd95c59707f9ac"


def _mobile_qdq_params():
    model = onnx.load(MOBILE_INT8)
    init = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    scale = np.asarray(init["input_scale"], dtype=np.float32).reshape(())
    zp = np.asarray(init["input_zero_point"]).reshape(())
    return float(scale), int(zp)


def build_qdq_slice(path, scale, zp, *, per_axis=False, bad_zp_dtype=False):
    """Build the QDQ slice used by compile tests; returns the ORT input name."""
    if per_axis:
        scale_t = helper.make_tensor("scale", TensorProto.FLOAT, [3],
                                     [0.1, 0.2, 0.3])
        zp_t = helper.make_tensor("zp", TensorProto.UINT8, [3], [0, 0, 0])
        axis = 1
    else:
        scale_t = helper.make_tensor("scale", TensorProto.FLOAT, [],
                                     [float(scale)])
        zp_t = helper.make_tensor("zp", TensorProto.UINT8, [], [int(zp)])
        axis = 0
    inits = [scale_t, zp_t]
    if bad_zp_dtype:
        inits.append(helper.make_tensor("zp2", TensorProto.INT8, [], [-5]))
        dq_zp = "zp2"
    else:
        dq_zp = "zp"
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, list(INPUT_SHAPE))
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, list(INPUT_SHAPE))
    q = helper.make_node("QuantizeLinear", ["input", "scale", "zp"], ["q"], axis=axis)
    dq = helper.make_node("DequantizeLinear", ["q", "scale", dq_zp], ["out"], axis=axis)
    graph = helper.make_graph([q, dq], "qdq_slice", [inp], [out], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def _ort_golden(path, feed):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return sess.run(None, {sess.get_inputs()[0].name: feed})[0]


def _run_interpret_f32(result, x):
    """Feed physical NHWC bytes into result.legacy_ir and decode the output."""
    ir = copy.deepcopy(result.legacy_ir)
    ent_in = result.io_layout["inputs"]["input"]
    ent_out = result.io_layout["outputs"]["out"]
    self_pad = ent_in.get("channel_pad", ent_in["physical_shape"][-1])
    # NCHW -> NHWC physical (channel pad allowed by io_layout).
    xh = np.transpose(x, (0, 2, 3, 1)).astype("<f4")
    if self_pad != xh.shape[-1]:
        pad = np.zeros((xh.shape[0], xh.shape[1], xh.shape[2], self_pad), dtype="<f4")
        pad[..., :xh.shape[-1]] = xh
        xh = pad
    raw_in = np.ascontiguousarray(xh).tobytes()
    hit = 0
    for it in ir.get("inputs", []):
        if it["name"] == ent_in["buffer"]:
            it["init"] = "hex:" + raw_in.hex()
            hit += 1
    assert hit == 1, (ent_in["buffer"], [it["name"] for it in ir.get("inputs", [])])
    env = GC.interpret(ir, result.compiled)
    nbytes = int(np.prod(ent_out["logical_shape"])) * 4
    raw = env[ent_out["buffer"]][:nbytes].tobytes()
    phys_shape = tuple(int(v) for v in ent_out["physical_shape"])
    y = np.frombuffer(raw, dtype="<f4").reshape(phys_shape)
    c = int(ent_out["logical_shape"][1])
    y = np.transpose(y[..., :c], (0, 3, 1, 2))
    return np.ascontiguousarray(y)


def _sha_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _plan_elf_kernels(raw_plan):
    counts = {}
    for line in raw_plan.splitlines():
        if not line.startswith(b"node "):
            continue
        parts = line.split()
        if len(parts) >= 4:
            key = (parts[2].decode("ascii", "replace"),
                   parts[3].decode("ascii", "replace"))
            counts[key] = counts.get(key, 0) + 1
    return counts


def _assert_quant_tokens(test, raw_plan, q_refs, qs_refs):
    """B6: quant.elf 只绑 quant_u8，quant_stock.elf 只绑 stock quant 内核。"""
    counts = _plan_elf_kernels(raw_plan)
    test.assertEqual(counts.get(("quant.elf", "quant_u8"), 0), q_refs)
    test.assertEqual(counts.get(("quant_stock.elf", QUANT_STOCK_KERNEL)), qs_refs)
    test.assertEqual(raw_plan.count(b"quant.elf"), q_refs)
    test.assertEqual(raw_plan.count(b"quant_stock.elf"), qs_refs)
    for (elf, kern) in counts:
        if elf == "quant.elf":
            test.assertEqual(kern, "quant_u8", (elf, kern))
        if elf == "quant_stock.elf":
            test.assertEqual(kern, QUANT_STOCK_KERNEL, (elf, kern))


def _run_cli(args, timeout=180):
    return subprocess.run([sys.executable, CLI] + args, capture_output=True,
                          text=True, timeout=timeout, cwd=ROOT)


class Int8QdqGraphCompileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="xmnpu_i8_compile_")
        cls.scale, cls.zp = _mobile_qdq_params()
        assert cls.scale == float(np.float32(0.018658448)), cls.scale
        assert cls.zp == 114, cls.zp
        cls.model = os.path.join(cls.tmp.name, "qdq_slice.onnx")
        build_qdq_slice(cls.model, cls.scale, cls.zp)
        rng = np.random.default_rng(SEED)
        cls.x = rng.standard_normal(INPUT_SHAPE).astype(np.float32)
        cls.golden = _ort_golden(cls.model, cls.x)
        cls.input_sha = hashlib.sha256(cls.x.tobytes()).hexdigest()
        cls.golden_sha = hashlib.sha256(cls.golden.tobytes()).hexdigest()
        assert cls.input_sha == SEED_INPUT_SHA, cls.input_sha
        assert cls.golden_sha == GOLDEN_SHA, cls.golden_sha

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_semantic_lowering_unchanged_and_qdq_interpret(self):
        """旧语义契约保留：lower_graph 仍输出 quant_u8_f32/dequant_u8_f32。"""
        g = IM.import_onnx(self.model)
        lr = L.lower_graph(g, precision="f32")
        self.assertEqual(lr.stats.get("schema"), "xmnpu_int8_semantic_v1")
        self.assertEqual(lr.stats.get("op_counts"),
                         {"dequant_u8_f32": 1, "quant_u8_f32": 1})
        self.assertEqual(I8.lower_native_qdq(copy.deepcopy(lr.legacy_ir)), 2)
        got = I8.interpret_ir(lr.legacy_ir, {"input": self.x})["out"]
        self.assertTrue(np.array_equal(got, self.golden))

    def test_lower_native_qdq_switch_matrix(self):
        """quant_mode/use_dd/strict_dd/approx 开关矩阵：默认 DD，显式 approx 走近似。"""
        g = IM.import_onnx(self.model)
        lr = L.lower_graph(g, precision="f32")

        # 默认：严格 DD
        ir_dd = copy.deepcopy(lr.legacy_ir)
        self.assertEqual(I8.lower_native_qdq(ir_dd), 2)
        ops_dd = [n.get("op") for n in ir_dd["nodes"]]
        self.assertIn("quant_dd_u8", ops_dd)
        self.assertNotIn("quant_u8", ops_dd)

        # 显式近似路径
        ir_ap = copy.deepcopy(lr.legacy_ir)
        self.assertEqual(I8.lower_native_qdq(ir_ap, approx=True), 2)
        ops_ap = [n.get("op") for n in ir_ap["nodes"]]
        self.assertIn("quant_u8", ops_ap)
        self.assertNotIn("quant_dd_u8", ops_ap)

        # use_dd=False 等价近似
        ir_ud = copy.deepcopy(lr.legacy_ir)
        self.assertEqual(I8.lower_native_qdq(ir_ud, use_dd=False), 2)
        ops_ud = [n.get("op") for n in ir_ud["nodes"]]
        self.assertNotIn("quant_dd_u8", ops_ud)

        # strict_dd=False 等价近似
        ir_sd = copy.deepcopy(lr.legacy_ir)
        self.assertEqual(I8.lower_native_qdq(ir_sd, strict_dd=False), 2)
        ops_sd = [n.get("op") for n in ir_sd["nodes"]]
        self.assertNotIn("quant_dd_u8", ops_sd)

        # quant_mode 显式
        ir_qm = copy.deepcopy(lr.legacy_ir)
        self.assertEqual(I8.lower_native_qdq(ir_qm, quant_mode="approx"), 2)
        self.assertNotIn("quant_dd_u8", [n.get("op") for n in ir_qm["nodes"]])
        ir_qd = copy.deepcopy(lr.legacy_ir)
        self.assertEqual(I8.lower_native_qdq(ir_qd, quant_mode="dd"), 2)
        self.assertIn("quant_dd_u8", [n.get("op") for n in ir_qd["nodes"]])

    def test_api_compile_plan_interpret_bitwise_zero_mismatch(self):
        out = os.path.join(self.tmp.name, "api_out")
        res = XC.compile_model(self.model, precision="f32", out_dir=out,
                               emit_plan=True, run_reference=False)
        self.assertEqual(res.status, "ok")
        self.assertGreater(res.plan_bytes, 0)
        self.assertEqual(res.lowering_stats.get("native_qdq_converted"), 2)
        ops = [n.get("op") for n in res.legacy_ir["nodes"]]
        self.assertNotIn("quant_u8_f32", ops)
        self.assertNotIn("dequant_u8_f32", ops)
        self.assertIn("elem_affine_f32", ops)
        self.assertIn("dense_u8_f32", ops)
        self.assertTrue(os.path.exists(res.plan_path))
        plan_sha = _sha_file(res.plan_path)
        self.assertEqual(plan_sha, FROZEN_PLAN_SHA)
        self.assertEqual(res.plan_bytes, 5986)
        got = _run_interpret_f32(res, self.x)
        self.assertTrue(np.array_equal(got.view(np.uint32),
                                       self.golden.view(np.uint32)),
                        "interpret vs ORT golden mismatch")
        self.assertEqual(int(np.count_nonzero(got != self.golden)), 0)
        self.assertEqual(hashlib.sha256(got.tobytes()).hexdigest(), GOLDEN_SHA)

    def test_cli_plan_and_analyze_only_human(self):
        out = os.path.join(self.tmp.name, "cli_out")
        r = _run_cli([self.model, "--precision", "f32", "--default-batch", "1",
                      "--json", "--out", out])
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        self.assertNotIn("Traceback", r.stderr)
        with open(os.path.join(out, "compile_report.json"), encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep.get("status"), "ok")
        low = rep.get("lowering", {})
        self.assertTrue(low.get("supported"))
        self.assertTrue(low.get("quant_route"))
        self.assertEqual(low.get("stats", {}).get("native_qdq_converted"), 2)
        self.assertEqual(_sha_file(os.path.join(out, "plan.xkg")),
                         FROZEN_PLAN_SHA)
        # G6: human-readable --analyze-only must not KeyError on plan_bytes.
        r2 = _run_cli([self.model, "--precision", "f32", "--default-batch", "1",
                       "--analyze-only"])
        self.assertEqual(r2.returncode, 0, r2.stderr[-600:])
        self.assertNotIn("KeyError", r2.stderr)
        self.assertNotIn("Traceback", r2.stderr)
        self.assertIn("lowering: ok (analyze-only: no plan compiled)", r2.stdout)
        r3 = _run_cli([self.model, "--precision", "f32", "--default-batch", "1",
                       "--analyze-only", "--json"])
        self.assertEqual(r3.returncode, 0, r3.stderr[-600:])
        rep3 = json.loads(r3.stdout)
        self.assertEqual(rep3.get("status"), "analyze_only")
        self.assertTrue(rep3.get("lowering", {}).get("supported"))

    def test_opt_memplan_keep_bitwise_golden_and_bundle(self):
        base_out = os.path.join(self.tmp.name, "base_ref")
        base = XC.compile_model(self.model, precision="f32", run_reference=True,
                                out_dir=base_out)
        self.assertEqual(base.status, "ok")
        self.assertTrue(base.outputs_fnv64)
        for kw in ({"optimize": True}, {"memplan": True},
                   {"optimize": True, "memplan": True}):
            res = XC.compile_model(self.model, precision="f32",
                                   run_reference=True, **kw)
            self.assertEqual(res.status, "ok", kw)
            self.assertGreater(res.plan_bytes, 0, kw)
            self.assertEqual(dict(res.outputs_fnv64), dict(base.outputs_fnv64), kw)
            got = _run_interpret_f32(res, self.x)
            self.assertTrue(np.array_equal(got.view(np.uint32),
                                           self.golden.view(np.uint32)), kw)
        bundle = os.path.join(self.tmp.name, "bundle")
        rb = XC.compile_model(self.model, precision="f32",
                              out_dir=os.path.join(self.tmp.name, "bundle_out"),
                              bundle_dir=bundle, bundle_preflight=True)
        self.assertEqual(rb.status, "ok")
        self.assertTrue(os.path.exists(os.path.join(bundle, "plan.xkg")))
        self.assertTrue(os.path.exists(os.path.join(bundle, "preflight.json")))
        self.assertTrue(os.path.exists(os.path.join(bundle, "manifest.json")))

    def test_whole_mobile_compile_interpret_matches_golden(self):
        """真实 mobilenetv2_int8 整图离线 compile→plan→interpret 逐位 0 mismatch。"""
        import xmnpu_int8_device as D

        ir0, feed, golden = D.load_model_ir("mobile")
        out = os.path.join(self.tmp.name, "mobile_api")
        res = XC.compile_model(MOBILE_INT8, default_batch=1, precision="f32",
                               run_reference=False, out_dir=out)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.plan_bytes, MOBILE_PLAN_BYTES)
        self.assertEqual(_sha_file(res.plan_path), MOBILE_PLAN_SHA)
        self.assertEqual(res.lowering_stats.get("native_qdq_converted"), 3)
        self.assertEqual(res.lowering_stats.get("int8_native_expanded"), 69)
        # 动态 elem ELF 与 plan 一并物化；CLI/API report 含 name/path/bytes/sha256。
        self.assertEqual(res.elem_elf_path, os.path.join(out, MOBILE_ELEM_ELF))
        self.assertEqual(res.elem_elf_sha256, MOBILE_ELEM_ELF_SHA)
        self.assertEqual(_sha_file(res.elem_elf_path), MOBILE_ELEM_ELF_SHA)
        self.assertEqual(os.path.getsize(res.elem_elf_path), MOBILE_ELEM_ELF_BYTES)
        ee = res.report.get("elem_elf")
        self.assertEqual(ee.get("name"), MOBILE_ELEM_ELF)
        self.assertEqual(ee.get("path"), res.elem_elf_path)
        self.assertEqual(ee.get("bytes"), MOBILE_ELEM_ELF_BYTES)
        self.assertEqual(ee.get("sha256"), MOBILE_ELEM_ELF_SHA)
        raw_plan = open(res.plan_path, "rb").read()
        self.assertEqual(raw_plan.count(b"exactconv_int8.elf"), MOBILE_EXACTCONV8_REFS)
        self.assertEqual(raw_plan.count(b"exactconv.elf"), 0)
        _assert_quant_tokens(self, raw_plan, MOBILE_QUANT_U8_REFS,
                             MOBILE_QUANT_STOCK_REFS)
        ops = {n.get("op") for n in res.legacy_ir["nodes"]}
        self.assertNotIn("qconv_i8", ops)
        self.assertNotIn("qlinear_add_u8", ops)
        self.assertNotIn("qgap_u8", ops)
        # GC native plan has real kernels (copy2d/dense/elem/stock_quant).
        self.assertIn("copy2d", ops)
        env0 = D.init_physical_env(ir0, feed)
        ent_in = res.io_layout["inputs"]["input"]
        ir = copy.deepcopy(res.legacy_ir)
        hit = 0
        raw = np.ascontiguousarray(env0[ent_in["buffer"]]).tobytes()
        for it in ir.get("inputs", []):
            if it["name"] == ent_in["buffer"]:
                it["init"] = "hex:" + raw.hex()
                hit += 1
        self.assertEqual(hit, 1)
        env = GC.interpret(ir, res.compiled)
        ent_out = res.io_layout["outputs"]["output"]
        nbytes = int(np.prod(ent_out["logical_shape"])) * 4
        got = np.frombuffer(
            np.ascontiguousarray(env[ent_out["buffer"]])[:nbytes].tobytes(),
            dtype="<f4").reshape(ent_out["logical_shape"]).copy()
        self.assertTrue(np.array_equal(got.view(np.uint32),
                                       golden.view(np.uint32)))
        self.assertEqual(int(np.count_nonzero(got != golden)), 0)
        self.assertEqual(hashlib.sha256(got.tobytes()).hexdigest(),
                         MOBILE_OUTPUT_SHA)

    def test_whole_shuffle_compile_interpret_matches_golden(self):
        """真实 shufflenetv2_int8 整图离线 compile→plan→interpret 逐位 0 mismatch。"""
        import xmnpu_int8_device as D

        ir0, feed, golden = D.load_model_ir("shuffle")
        self.assertEqual(
            hashlib.sha256(np.ascontiguousarray(feed, dtype="<f4").tobytes()).hexdigest(),
            SHUFFLE_FEED_SHA)
        self.assertEqual(
            hashlib.sha256(np.ascontiguousarray(golden, dtype="<f4").tobytes()).hexdigest(),
            SHUFFLE_GOLDEN_SHA)
        out = os.path.join(self.tmp.name, "shuffle_api")
        res = XC.compile_model(SHUFFLE_INT8, default_batch=1, precision="f32",
                               run_reference=False, out_dir=out)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.plan_bytes, SHUFFLE_PLAN_BYTES)
        self.assertEqual(_sha_file(res.plan_path), SHUFFLE_PLAN_SHA)
        self.assertEqual(res.lowering_stats.get("native_qdq_converted"), 52)
        self.assertEqual(res.lowering_stats.get("int8_native_expanded"), 189)
        self.assertEqual(res.elem_elf_path, os.path.join(out, SHUFFLE_ELEM_ELF))
        self.assertEqual(res.elem_elf_sha256, SHUFFLE_ELEM_ELF_SHA)
        self.assertEqual(_sha_file(res.elem_elf_path), SHUFFLE_ELEM_ELF_SHA)
        self.assertEqual(os.path.getsize(res.elem_elf_path), SHUFFLE_ELEM_ELF_BYTES)
        ee = res.report.get("elem_elf")
        self.assertEqual(ee.get("name"), SHUFFLE_ELEM_ELF)
        self.assertEqual(ee.get("path"), res.elem_elf_path)
        self.assertEqual(ee.get("bytes"), SHUFFLE_ELEM_ELF_BYTES)
        self.assertEqual(ee.get("sha256"), SHUFFLE_ELEM_ELF_SHA)
        raw_plan = open(res.plan_path, "rb").read()
        self.assertEqual(raw_plan.count(b"exactconv_int8.elf"), SHUFFLE_EXACTCONV8_REFS)
        self.assertEqual(raw_plan.count(b"exactconv.elf"), 0)
        _assert_quant_tokens(self, raw_plan, SHUFFLE_QUANT_U8_REFS,
                             SHUFFLE_QUANT_STOCK_REFS)
        ops = {n.get("op") for n in res.legacy_ir["nodes"]}
        for op in ("maxpool_u8", "reduce_mean_f32", "reshape_f32",
                   "transpose_f32", "concat_f32", "split_f32",
                   "qconv_i8", "qlinear_add_u8", "qlinear_matmul_u8"):
            self.assertNotIn(op, ops)
        env0 = D.init_physical_env(ir0, feed)
        ent_in = res.io_layout["inputs"]["input"]
        ent_out = res.io_layout["outputs"]["output"]
        ir = copy.deepcopy(res.legacy_ir)
        hit = 0
        raw = np.ascontiguousarray(env0[ent_in["buffer"]]).tobytes()
        for it in ir.get("inputs", []):
            if it["name"] == ent_in["buffer"]:
                it["init"] = "hex:" + raw.hex()
                hit += 1
        self.assertEqual(hit, 1)
        env = GC.interpret(ir, res.compiled)
        nbytes = int(np.prod(ent_out["logical_shape"])) * 4
        got = np.frombuffer(
            np.ascontiguousarray(env[ent_out["buffer"]])[:nbytes].tobytes(),
            dtype="<f4").reshape(ent_out["logical_shape"]).copy()
        self.assertEqual(int(np.count_nonzero(got != golden)), 0)
        self.assertEqual(hashlib.sha256(got.tobytes()).hexdigest(),
                         SHUFFLE_GOLDEN_SHA)

    def test_cli_whole_shuffle_emits_real_plan(self):
        """CLI 同样可离线生成 shufflenetv2_int8 整图真实 plan。"""
        out = os.path.join(self.tmp.name, "shuffle_cli")
        r = _run_cli([SHUFFLE_INT8, "--precision", "f32", "--default-batch", "1",
                      "--json", "--out", out], timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        self.assertNotIn("Traceback", r.stderr)
        rep = json.loads(r.stdout)
        self.assertEqual(rep.get("status"), "ok")
        low = rep.get("lowering", {})
        self.assertTrue(low.get("quant_route"))
        self.assertEqual(low.get("stats", {}).get("native_qdq_converted"), 52)
        self.assertEqual(low.get("stats", {}).get("int8_native_expanded"), 189)
        plan = os.path.join(out, "plan.xkg")
        self.assertTrue(os.path.exists(plan))
        self.assertEqual(os.path.getsize(plan), SHUFFLE_PLAN_BYTES)
        self.assertEqual(_sha_file(plan), SHUFFLE_PLAN_SHA)
        ee = rep.get("elem_elf", {})
        self.assertEqual(ee.get("name"), SHUFFLE_ELEM_ELF)
        self.assertEqual(ee.get("path"), os.path.join(out, SHUFFLE_ELEM_ELF))
        self.assertEqual(ee.get("bytes"), SHUFFLE_ELEM_ELF_BYTES)
        self.assertEqual(ee.get("sha256"), SHUFFLE_ELEM_ELF_SHA)
        self.assertEqual(_sha_file(ee["path"]), SHUFFLE_ELEM_ELF_SHA)
        raw_plan = open(plan, "rb").read()
        self.assertEqual(raw_plan.count(b"exactconv_int8.elf"), SHUFFLE_EXACTCONV8_REFS)
        self.assertEqual(raw_plan.count(b"exactconv.elf"), 0)
        _assert_quant_tokens(self, raw_plan, SHUFFLE_QUANT_U8_REFS,
                             SHUFFLE_QUANT_STOCK_REFS)

    def test_out_dir_elem_elf_and_idempotency(self):
        """out_dir 物化动态 elem ELF；重复编译同一 out_dir 幂等。"""
        out = os.path.join(self.tmp.name, "elem_out")
        # 完整图 plan 现在含 quant_stock.elf token；bundle 侧 alias 由 lead 接续
        # （xmnpu_kgraph_bundle 不在本任务范围），故此处只验证 out_dir/elem 幂等。
        # QDQ 切片的 bundle 导出/preflight 仍由 test_opt_memplan... 覆盖。
        r1 = XC.compile_model(SHUFFLE_INT8, default_batch=1, precision="f32",
                              run_reference=False, out_dir=out)
        self.assertEqual(r1.status, "ok")
        self.assertEqual(_sha_file(r1.plan_path), SHUFFLE_PLAN_SHA)
        self.assertEqual(_sha_file(os.path.join(out, SHUFFLE_ELEM_ELF)),
                         SHUFFLE_ELEM_ELF_SHA)
        self.assertEqual(
            sorted(n for n in os.listdir(out)
                   if n.startswith("elem_") and n.endswith(".elf")),
            [SHUFFLE_ELEM_ELF])
        # 同一 out_dir 重复编译幂等：plan / elem ELF 内容不变，不产生重复项。
        r2 = XC.compile_model(SHUFFLE_INT8, default_batch=1, precision="f32",
                              run_reference=False, out_dir=out)
        self.assertEqual(r2.status, "ok")
        self.assertEqual(r2.elem_elf_path, r1.elem_elf_path)
        self.assertEqual(r2.elem_elf_sha256, SHUFFLE_ELEM_ELF_SHA)
        self.assertEqual(_sha_file(os.path.join(out, "plan.xkg")), SHUFFLE_PLAN_SHA)
        self.assertEqual(_sha_file(os.path.join(out, SHUFFLE_ELEM_ELF)),
                         SHUFFLE_ELEM_ELF_SHA)

    def test_negative_unsupported_int8_geometry_and_qdq_cli(self):
        """未覆盖几何的语义节点给 E_INT8_OP_UNSUPPORTED；per-axis QDQ CLI 受控失败无假 plan。"""
        g = IM.import_onnx(SHUFFLE_INT8)
        lr = L.lower_graph(g, precision="f32")
        base = lr.legacy_ir
        cases = [
            ("maxpool_u8", {"ceil_mode": 1}, "ceil_mode"),
            ("reduce_mean_f32", {"axes": [1, 2]}, "axes [2,3]"),
            ("concat_f32", {"axis": 0}, "channel axis=1"),
            ("split_f32", {"axis": 2}, "channel axis=1"),
        ]
        for op, attrs, needle in cases:
            ir = copy.deepcopy(base)
            nd = next(n for n in ir["nodes"] if n.get("op") == op)
            nd.setdefault("attrs", {}).update(attrs)
            with self.assertRaises(IR.XmnpuError, msg=op) as cm:
                I8OPS.lower_graph(ir)
            self.assertEqual(cm.exception.code, "E_INT8_OP_UNSUPPORTED", op)
            self.assertIn(op, str(cm.exception), op)
            self.assertIn(needle, str(cm.exception), op)
        # CLI per-axis QDQ: structured E_INT8_QDQ_UNSUPPORTED, exit 2, no plan file.
        pa = os.path.join(self.tmp.name, "per_axis_cli.onnx")
        build_qdq_slice(pa, self.scale, self.zp, per_axis=True)
        out = os.path.join(self.tmp.name, "per_axis_cli_out")
        r = _run_cli([pa, "--precision", "f32", "--default-batch", "1",
                      "--json", "--out", out])
        self.assertEqual(r.returncode, 2, r.stderr[-400:])
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("E_INT8_QDQ_UNSUPPORTED", r.stdout + r.stderr)
        rep = json.loads(r.stdout)
        self.assertEqual(rep.get("error", {}).get("code"), "E_INT8_QDQ_UNSUPPORTED")
        self.assertFalse(os.path.exists(os.path.join(out, "plan.xkg")))

    def test_cli_whole_mobile_emits_real_plan(self):
        """CLI 同样可离线生成 mobilenetv2_int8 整图真实 plan（非假 plan）。"""
        out = os.path.join(self.tmp.name, "mobile_cli")
        r = _run_cli([MOBILE_INT8, "--precision", "f32", "--default-batch", "1",
                      "--json", "--out", out], timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        self.assertNotIn("Traceback", r.stderr)
        rep = json.loads(r.stdout)
        self.assertEqual(rep.get("status"), "ok")
        low = rep.get("lowering", {})
        self.assertTrue(low.get("supported"))
        self.assertTrue(low.get("quant_route"))
        self.assertEqual(low.get("stats", {}).get("native_qdq_converted"), 3)
        self.assertEqual(low.get("stats", {}).get("int8_native_expanded"), 69)
        plan = os.path.join(out, "plan.xkg")
        self.assertTrue(os.path.exists(plan))
        self.assertEqual(os.path.getsize(plan), MOBILE_PLAN_BYTES)
        self.assertEqual(_sha_file(plan), MOBILE_PLAN_SHA)
        ee = rep.get("elem_elf", {})
        self.assertEqual(ee.get("name"), MOBILE_ELEM_ELF)
        self.assertEqual(ee.get("path"), os.path.join(out, MOBILE_ELEM_ELF))
        self.assertEqual(ee.get("bytes"), MOBILE_ELEM_ELF_BYTES)
        self.assertEqual(ee.get("sha256"), MOBILE_ELEM_ELF_SHA)
        self.assertEqual(_sha_file(ee["path"]), MOBILE_ELEM_ELF_SHA)
        raw_plan = open(plan, "rb").read()
        self.assertEqual(raw_plan.count(b"exactconv_int8.elf"), MOBILE_EXACTCONV8_REFS)
        self.assertEqual(raw_plan.count(b"exactconv.elf"), 0)
        _assert_quant_tokens(self, raw_plan, MOBILE_QUANT_U8_REFS,
                             MOBILE_QUANT_STOCK_REFS)

    def test_reduce_mean_keepdims1_native_compile_and_interp(self):
        """reduce_mean_f32 keepdims=1 (N=1, NHWC rank4, axes=[2,3]) native lowering."""
        # Small deterministic [1,C,H,W] logical / [1,H,W,C] physical input.
        C, H, W = 3, 2, 4
        x = np.arange(1 * C * H * W, dtype=np.float32).reshape(1, C, H, W) / 7.0
        x_nhwc = np.ascontiguousarray(np.transpose(x, (0, 2, 3, 1)))
        # Semantic IR (as produced by lowering for a keepdims=1 ReduceMean).
        ir = {
            "inputs": [{"name": "in", "bytes": x_nhwc.nbytes,
                        "init": "hex:" + x_nhwc.tobytes().hex()}],
            "outputs": ["out"],
            "buffers": {
                "in": {"dtype": "f32", "shape": [1, C, H, W],
                       "physical_shape": [1, H, W, C], "layout": "NHWC",
                       "role": "input", "logical_name": "x"},
                "out": {"dtype": "f32", "shape": [1, C, 1, 1],
                        "physical_shape": [1, 1, 1, C], "layout": "NHWC",
                        "role": "output", "logical_name": "y"},
            },
            "nodes": [{"op": "reduce_mean_f32", "name": "rm", "in": ["in"],
                       "out": "out", "attrs": {"axes": [2, 3], "keepdims": 1}}],
        }
        # Reference: semantic interpreter / NumPy reference.
        ref = I8.interpret_ir(copy.deepcopy(ir), {"x": x})["y"]
        want = np.mean(x, axis=(2, 3), keepdims=True).astype(np.float32)
        np.testing.assert_allclose(ref, want, rtol=0, atol=1e-6)

        # Native lowering expands to GC primitives (in place; returns expanded count).
        ir2 = copy.deepcopy(ir)
        n_expanded = I8OPS.lower_graph(ir2)
        self.assertGreater(int(n_expanded), 0)
        ops = {n["op"] for n in ir2["nodes"]}
        self.assertNotIn("reduce_mean_f32", ops)
        self.assertIn("copy2d", ops)
        self.assertIn("tile_add_f32", ops)

        # GC compile + interpret on the lowered native IR.
        compiled = GC.compile_graph(ir2)
        env = GC.interpret(ir2, compiled)
        raw = env["out"][:C * 4].tobytes()
        got_phys = np.frombuffer(raw, dtype="<f4").reshape(1, 1, 1, C)
        got = np.transpose(got_phys, (0, 3, 1, 2))
        # Native recipe is sequential sum + exact /N (same as keepdims=0);
        # it may differ from np.mean by 1 f32 ulp on some values, but must
        # match the semantic interpreter reference's numeric intent closely.
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6)
        # Also verify exactness against the same sequential+exact-div recipe
        # the builder uses (deterministic, bit-level for this domain).
        seq = np.zeros((C,), dtype=np.float32)
        for k in range(H * W):
            seq = (seq + x[0, :, k // W, k % W].astype(np.float32)).astype(np.float32)
        n_sp = H * W
        ih = np.float32(np.float32(1.0) / np.float32(n_sp))
        q0 = (seq * ih).astype(np.float32)
        p = (q0 * np.float32(n_sp)).astype(np.float32)
        c = (q0 * np.float32(4097.0)).astype(np.float32)
        t = (c - q0).astype(np.float32)
        ah = (c - t).astype(np.float32)
        al = (q0 - ah).astype(np.float32)
        e1 = (ah * np.float32(n_sp)).astype(np.float32)
        e2 = (e1 - p).astype(np.float32)
        e3 = (al * np.float32(n_sp)).astype(np.float32)
        e = (e2 + e3).astype(np.float32)
        r1 = (seq - p).astype(np.float32)
        r = (r1 - e).astype(np.float32)
        c2 = (r * ih).astype(np.float32)
        q = (q0 + c2).astype(np.float32)
        np.testing.assert_array_equal(got.reshape(-1), q)
        # keepdims=1 must preserve logical [1,C,1,1] / NHWC physical [1,1,1,C].
        self.assertEqual(list(got.shape), [1, C, 1, 1])

    def test_reduce_mean_keepdims1_negative_cases(self):
        """keepdims=1 native lowering rejects unsupported shapes/attrs; keepdims=0 still ok."""
        def mk(keepdims=1, oshape=None, olayout="NHWC", ophys=None, axes=(2, 3), xshape=(1, 3, 2, 4)):
            C = xshape[1]
            if oshape is None:
                oshape = [1, C, 1, 1] if keepdims == 1 else [1, C]
            if ophys is None:
                ophys = [1, 1, 1, C] if keepdims == 1 else [1, C]
            return {
                "inputs": [], "outputs": ["out"],
                "buffers": {
                    "in": {"dtype": "f32", "shape": list(xshape),
                           "physical_shape": [xshape[0], xshape[2], xshape[3], xshape[1]],
                           "layout": "NHWC", "role": "input"},
                    "out": {"dtype": "f32", "shape": list(oshape),
                            "physical_shape": list(ophys), "layout": olayout,
                            "role": "output"},
                },
                "nodes": [{"op": "reduce_mean_f32", "name": "rm", "in": ["in"],
                           "out": "out", "attrs": {"axes": list(axes), "keepdims": keepdims}}],
            }

        # keepdims=0 positive control (must still compile).
        ir0 = mk(keepdims=0, oshape=[1, 3], olayout="NC", ophys=[1, 3])
        n0 = I8OPS.lower_graph(ir0)
        self.assertGreater(int(n0), 0)

        # keepdims=1 wrong output shape (kept rank-2) -> reject.
        with self.assertRaises(IR.XmnpuError) as cm:
            I8OPS.lower_graph(mk(keepdims=1, oshape=[1, 3], olayout="NC", ophys=[1, 3]))
        self.assertEqual(cm.exception.code, "E_INT8_OP_UNSUPPORTED")
        self.assertIn("keepdims=1", str(cm.exception))

        # keepdims=1 wrong layout.
        with self.assertRaises(IR.XmnpuError) as cm:
            I8OPS.lower_graph(mk(keepdims=1, oshape=[1, 3, 1, 1], olayout="NC", ophys=[1, 1, 1, 3]))
        self.assertEqual(cm.exception.code, "E_INT8_OP_UNSUPPORTED")

        # unsupported keepdims value.
        with self.assertRaises(IR.XmnpuError) as cm:
            I8OPS.lower_graph(mk(keepdims=2, oshape=[1, 3, 1, 1], olayout="NHWC", ophys=[1, 1, 1, 3]))
        self.assertEqual(cm.exception.code, "E_INT8_OP_UNSUPPORTED")
        self.assertIn("keepdims", str(cm.exception))

        # non-batch-1 still rejected for keepdims=1.
        with self.assertRaises(IR.XmnpuError) as cm:
            I8OPS.lower_graph(mk(keepdims=1, xshape=(2, 3, 2, 4)))
        self.assertEqual(cm.exception.code, "E_INT8_OP_UNSUPPORTED")
        self.assertIn("batch", str(cm.exception).lower())

    def test_quant_elf_token_split_no_flat_basename_conflict(self):
        """B6 回归：quant.elf/quant_stock.elf 在 flat 目录并存且内核各自可解析。"""
        import shutil

        flat = os.path.join(self.tmp.name, "flat_elfs")
        os.makedirs(flat)
        q_src = os.path.join(ROOT, "artifacts", "xmnpu", "kernels", "quant.elf")
        qs_src = os.path.join(ROOT, "artifacts", "xmnpu", "quantraw", "quant.elf")
        q_dst = os.path.join(flat, "quant.elf")
        qs_dst = os.path.join(flat, "quant_stock.elf")
        shutil.copyfile(q_src, q_dst)
        shutil.copyfile(qs_src, qs_dst)
        self.assertEqual(_sha_file(q_dst), QUANT_ELF_SHA)
        self.assertEqual(_sha_file(qs_dst), QUANT_STOCK_ELF_SHA)
        self.assertNotEqual(_sha_file(q_dst), _sha_file(qs_dst))
        with open(q_dst, "rb") as f:
            qb = f.read()
        with open(qs_dst, "rb") as f:
            qsb = f.read()
        # 两个内核符号各自只在一个 ELF 中：flat 目录无法混用。
        self.assertIn(b"quant_u8", qb)
        self.assertNotIn(QUANT_STOCK_KERNEL.encode(), qb)
        self.assertIn(QUANT_STOCK_KERNEL.encode(), qsb)
        self.assertNotIn(b"quant_u8", qsb)
        for tag, onnx_path, q_refs, qs_refs in (
                ("mobile", MOBILE_INT8, MOBILE_QUANT_U8_REFS,
                 MOBILE_QUANT_STOCK_REFS),
                ("shuffle", SHUFFLE_INT8, SHUFFLE_QUANT_U8_REFS,
                 SHUFFLE_QUANT_STOCK_REFS)):
            out = os.path.join(self.tmp.name, "b6_" + tag)
            res = XC.compile_model(onnx_path, default_batch=1, precision="f32",
                                   run_reference=False, out_dir=out)
            self.assertEqual(res.status, "ok", tag)
            with open(res.plan_path, "rb") as f:
                raw = f.read()
            _assert_quant_tokens(self, raw, q_refs, qs_refs)
            counts = _plan_elf_kernels(raw)
            # 每个 plan 节点 kernel 都能在 flat 目录对应 basename 的 ELF 中找到。
            for (elf, kern) in counts:
                if elf not in ("quant.elf", "quant_stock.elf"):
                    continue
                blob = qb if elf == "quant.elf" else qsb
                self.assertIn(kern.encode("ascii"), blob, (tag, elf, kern))

    def test_negative_qdq_per_axis_dtype_shape_diagnostics(self):
        pa = os.path.join(self.tmp.name, "per_axis.onnx")
        build_qdq_slice(pa, self.scale, self.zp, per_axis=True)
        with self.assertRaises(IR.XmnpuError) as cm:
            XC.compile_model(pa, precision="f32")
        self.assertEqual(cm.exception.code, "E_INT8_QDQ_UNSUPPORTED")
        self.assertIn("per-tensor scalar f32", str(cm.exception))
        self.assertIn("quant_u8_f32", str(cm.exception))
        bad = os.path.join(self.tmp.name, "bad_zp.onnx")
        build_qdq_slice(bad, self.scale, self.zp, bad_zp_dtype=True)
        with self.assertRaises(IR.XmnpuError) as cm2:
            XC.compile_model(bad, precision="f32")
        self.assertEqual(cm2.exception.code, "E_DTYPE")
        self.assertTrue(cm2.exception.diagnostics)
        self.assertEqual(cm2.exception.diagnostics[0].op, "DequantizeLinear")
        # axis size mismatch is caught at import/shape inference, not a traceback.
        shape_bad = os.path.join(self.tmp.name, "shape_bad.onnx")
        inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 4, 4])
        out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 4, 4])
        q = helper.make_node("QuantizeLinear", ["input", "scale", "zp"], ["q"], axis=0)
        dq = helper.make_node("DequantizeLinear", ["q", "scale", "zp"], ["out"], axis=0)
        graph = helper.make_graph(
            [q, dq], "shape_bad", [inp], [out],
            [helper.make_tensor("scale", TensorProto.FLOAT, [3], [0.1, 0.2, 0.3]),
             helper.make_tensor("zp", TensorProto.UINT8, [3], [0, 0, 0])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 7
        onnx.save(model, shape_bad)
        with self.assertRaises(IR.XmnpuError) as cm3:
            XC.compile_model(shape_bad, precision="f32")
        self.assertEqual(cm3.exception.code, "E_SHAPE_INFER")
        self.assertTrue(cm3.exception.diagnostics)

    def test_i8_qdq_slice_compiles_and_matches_ort(self):
        """i8 输出 dtype 走 quant_i8/dense_i8_f32，同样 0 mismatch。"""
        import copy as _copy
        path = os.path.join(self.tmp.name, "qdq_i8.onnx")
        shape = (1, 3, 16, 16)
        inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, list(shape))
        out = helper.make_tensor_value_info("out", TensorProto.FLOAT, list(shape))
        q = helper.make_node("QuantizeLinear", ["input", "scale", "zp"], ["q"], axis=0)
        dq = helper.make_node("DequantizeLinear", ["q", "scale", "zp"], ["out"], axis=0)
        graph = helper.make_graph(
            [q, dq], "qdq_i8", [inp], [out],
            [helper.make_tensor("scale", TensorProto.FLOAT, [], [0.05]),
             helper.make_tensor("zp", TensorProto.INT8, [], [-5])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 7
        onnx.save(model, path)
        x = np.random.default_rng(SEED).standard_normal(shape).astype(np.float32)
        golden = _ort_golden(path, x)
        res = XC.compile_model(path, precision="f32")
        self.assertEqual(res.status, "ok")
        self.assertGreater(res.plan_bytes, 0)
        self.assertEqual(res.lowering_stats.get("native_qdq_converted"), 2)
        ir = _copy.deepcopy(res.legacy_ir)
        phys = np.ascontiguousarray(np.transpose(x, (0, 2, 3, 1)).astype("<f4"))
        for it in ir["inputs"]:
            if it["name"] == res.io_layout["inputs"]["input"]["buffer"]:
                it["init"] = "hex:" + phys.tobytes().hex()
        env = GC.interpret(ir, res.compiled)
        buf = res.io_layout["outputs"]["out"]["buffer"]
        raw = env[buf][:phys.nbytes].tobytes()
        got = np.transpose(np.frombuffer(raw, dtype="<f4").reshape(1, 16, 16, 3),
                           (0, 3, 1, 2))
        self.assertTrue(np.array_equal(got, golden))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    unittest.main(verbosity=2)
